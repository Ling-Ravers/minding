"""peripheral.py -- bound-tokenizer/checkpoint I/O and greedy generation.
Mirrors src/peripheral.rs: output/advanceoutput/tokenizer.bin is bound to
output/advanceoutput/first.pth by an FNV-1a fingerprint, so resume and generation use
the checkpoint's tokenizer and never rebuild it.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer import BPETokenizer  # noqa: E402
from core_forward import GPT  # noqa: E402

OUTPUT_DIR = Path("output/advanceoutput")
CKPT_PATH = OUTPUT_DIR / "first.pth"
TOKENIZER_PATH = OUTPUT_DIR / "tokenizer.bin"
TOK_MAGIC = b"MGB1"


def fnv1a64(data: bytes) -> int:
    """FNV-1a 64-bit, identical to master's Tokenizer::fingerprint."""
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b
        h = (h * 0x1000_0000_01b3) & 0xffffffffffffffff
    return h


def load_bound_tokenizer() -> tuple[str, int]:
    """Read output/advanceoutput/tokenizer.bin written by "Train from new"."""
    buf = TOKENIZER_PATH.read_bytes()
    if len(buf) < 12 or buf[:4] != TOK_MAGIC:
        raise ValueError(f"{TOKENIZER_PATH}: expected MGB1 header; train from new first")
    fp = int.from_bytes(buf[4:12], "little")
    merges = buf[12:]
    actual = fnv1a64(merges)
    if fp != actual:
        raise ValueError(f"{TOKENIZER_PATH} fingerprint mismatch: header {fp:016x}, data {actual:016x}")
    return merges.decode("utf-8"), fp


def write_bound_tokenizer(merges_path: str = "output/advanceoutput/bpe_merges.txt") -> int:
    """Bind the configured BPE merge table into output/advanceoutput/tokenizer.bin.
    Called only on "Train from new"; resume and generate never rewrite it."""
    merges = Path(merges_path).read_bytes()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = fnv1a64(merges)
    TOKENIZER_PATH.write_bytes(TOK_MAGIC + fp.to_bytes(8, "little") + merges)
    print(f"bound tokenizer written to {TOKENIZER_PATH} (fp={fp:016x})", flush=True)
    return fp


def check_bound_tokenizer() -> int:
    """Verify output/advanceoutput/tokenizer.bin header fp matches its content."""
    return load_bound_tokenizer()[1]


def checkpoint_arch(pt: Path) -> str | None:
    """Read the `arch` field from a checkpoint's pickle args (first 8 MiB).
    Older checkpoints carry the mix retriever weights (`wq_r`) instead."""
    head = pt.open("rb").read(8 * 1024 * 1024)
    for i in range(len(head) - 4):
        if head[i:i + 4] != b"arch":
            continue
        tail = head[i + 4:i + 36]
        if b"tradition" in tail:
            return "tradition"
        if b"mix" in tail:
            return "mix"
    return "mix" if b"wq_r" in head else None


def checkpoint_tokenizer(state: dict) -> tuple[str, int]:
    """Verify the checkpoint's embedded tokenizer against output/advanceoutput/tokenizer.bin."""
    merges = state.get("tokenizer")
    fp = state.get("tokenizer_fp")
    if not isinstance(merges, str) or not isinstance(fp, int):
        raise ValueError(f"{CKPT_PATH}: checkpoint has no bound tokenizer; retrain from new")
    actual = fnv1a64(merges.encode("utf-8"))
    if actual != fp:
        raise ValueError(f"checkpoint tokenizer fp mismatch: header {fp:016x}, data {actual:016x}")
    disk_merges, disk_fp = load_bound_tokenizer()
    if disk_fp != fp or disk_merges != merges:
        raise ValueError(f"{TOKENIZER_PATH} (fp {disk_fp:016x}) does not match {CKPT_PATH} (fp {fp:016x})")
    print(f"using bound tokenizer {TOKENIZER_PATH} (fp={fp:016x})", flush=True)
    return merges, fp


# Example sentence for the post-save sample (plain English, no Q&A wrapper so
# it reads as a normal prompt for any corpus).
SAMPLE_PROMPT = "<|bos|>The quick brown fox jumps over the lazy dog."


def save_checkpoint(step, args, model, opt, scaler, merges: str, fp: int):
    """Overwrite output/advanceoutput/first.pth with the bound tokenizer embedded.
    After saving, run a short greedy sample unless `--no-sample-after-save`
    was given (`args.sample_after_save` is False)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optim": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "args": vars(args),
        "tokenizer": merges,
        "tokenizer_fp": fp,
    }, CKPT_PATH)
    if not getattr(args, "sample_after_save", True):
        return
    model.eval()
    tok = BPETokenizer.from_text(merges)
    p_ids = tok.encode(SAMPLE_PROMPT)
    out = model.generate(p_ids, max_new=60, ctx_len=args.ctx_len)
    print(f"[sample step {step}] {tok.decode(out)!r}", flush=True)
    model.train()


def load_checkpoint(path: Path = CKPT_PATH) -> dict:
    if not path.is_file():
        raise ValueError(f"no checkpoint at {path}; train from new first")
    state = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint_tokenizer(state)
    return state


def generate(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT_PATH))
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-pen", type=float, default=1.1)
    args = ap.parse_args(argv)

    state = load_checkpoint(Path(args.ckpt))
    a = state.get("args") or {}
    model = GPT(arch=a.get("arch", "mix"), vocab_size=int(a.get("vocab", 24576)))
    model.load_state_dict(state["model"], strict=True)
    if torch.cuda.is_available():
        model.cuda()
    model.eval()
    tok = BPETokenizer.from_text(state["tokenizer"])
    print(f"[loaded GPU ckpt from {args.ckpt} (arch={model.arch})]", flush=True)
    text = args.prompt
    # Training wraps Q&A as "<|bos|>问：Q<|eos|><|bos|>答：A<|eos|>"; raw text
    # without that template is out-of-distribution.
    p_ids = tok.encode(text if ("<|bos|>" in text or "问：" in text)
                       else f"<|bos|>问：{text}<|eos|><|bos|>答：")
    if not p_ids:
        p_ids = [0]
    out = model.generate(
        p_ids, max_new=args.max_new, ctx_len=int(a.get("ctx_len", 2048)),
        temperature=args.temperature, top_k=args.top_k,
        top_p=args.top_p, rep_pen=args.rep_pen,
    )
    print("\n" + tok.decode(out), flush=True)


if __name__ == "__main__":
    generate()
