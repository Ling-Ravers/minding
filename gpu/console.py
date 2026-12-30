"""Pure-Python console for the minding GPU branch.

Owns the interactive menu, persisted config (gpu/train_config.json),
bound-tokenizer initialization and dispatch to the GPU train/generate
backends. Replaces the former Rust CLI; no Rust toolchain is needed.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "gpu"))

import peripheral  # noqa: E402
import train  # noqa: E402

CONFIG_PATH = ROOT / "gpu" / "train_config.json"

DEFAULTS = {
    "arch": "mix",
    "data": "dataset",
    "merges": "output/advanceoutput/bpe_merges.txt",
    "micro_batch": 4,
    "grad_accum": 16,
    "ctx_len": 2048,
    "lr": 0.001,
    "min_lr": 0.0003,
    "warmup": 1500,
    "max_steps": 20000,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "ckpt_every": 250,
    "sample_after_save": True,
    "dtype": "fp16",
    "temperature": 1.0,
    "top_k": 50,
    "top_p": 0.9,
    "rep_pen": 1.1,
    "sparse_warmup": 4000,
    "sparse_start": 8000,
    "sparse_topk": 128,
}

FIELDS = list(DEFAULTS)


def _enable_vt():
    """Enable ANSI escape processing so the menu can redraw in place."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            k.SetConsoleMode(h, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def select(items: list[str], prompt: str, default: int = 0) -> int | None:
    """Arrow-key menu on Windows consoles; numeric fallback without a TTY.

    In the TTY branch the menu is redrawn in place: before every repaint the
    cursor moves back up over the previously drawn block and clears it, so
    arrow keys never stack copies of the menu.
    """
    idx = default
    if sys.stdin.isatty() and os.name == "nt":
        import msvcrt
        _enable_vt()
        block_lines = len(items) + 2  # blank line + prompt + items
        first = True
        while True:
            if not first:
                sys.stdout.write(f"\033[{block_lines}A\033[J")
            first = False
            print(f"\n{prompt}")
            for i, item in enumerate(items):
                print(f"  {'>' if i == idx else ' '} {item}")
            sys.stdout.flush()
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                code = msvcrt.getwch()
                if code == "H":
                    idx = (idx - 1) % len(items)
                elif code == "P":
                    idx = (idx + 1) % len(items)
            elif ch == "\r":
                return idx
            elif ch == "\x1b":
                return None
    print(f"\n{prompt}")
    for i, item in enumerate(items):
        print(f"  [{i}] {item}")
    s = input("select (number, empty=cancel): ").strip()
    if not s:
        return None
    if s.isdigit() and int(s) < len(items):
        return int(s)
    print("invalid selection")
    return None


def load_cfg() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.is_file():
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    return cfg


def save_cfg(cfg: dict):
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def pick_corpus(cfg: dict) -> Path | None:
    """Resolve cfg['data'] into a corpus file.

    If cfg['data'] is already a file, return it. Otherwise treat it as the
    dataset folder, list its *.txt files, let the user pick one, save the pick
    into cfg['data'] and return None so the caller goes back to the menu (the
    next new/resume run uses the saved file). To switch corpus later, point
    cfg['data'] back at the dataset folder.
    """
    data = Path(cfg["data"])
    if data.is_file():
        return data
    folder = data if data.is_dir() else Path("dataset")
    files = sorted(folder.glob("*.txt")) if folder.is_dir() else []
    if not files:
        print("当前目录未找到可训练的语料，需要是 txt 文档", flush=True)
        return None
    idx = select([f.name for f in files], f"select corpus ({folder})")
    if idx is None:
        return None
    cfg["data"] = files[idx].as_posix()
    save_cfg(cfg)
    print(f"corpus selected: {files[idx].as_posix()} (saved; choose new/resume again)", flush=True)
    return None


def prepare_corpus(corpus: Path, cfg: dict) -> Path | None:
    """Return a .u16 token stream for `corpus`, building the BPE table and
    encoding the text automatically when needed (no manual tools step).
    Everything generated goes under the output directory; dataset/ only
    holds the raw .txt files."""
    if corpus.suffix == ".u16":
        return corpus
    merges = Path(cfg["merges"])
    out_dir = merges.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if not merges.is_file():
        print(f"no BPE table at {merges}; training one from {corpus} ...", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "train_bpe.py"),
                            str(corpus), str(merges)])
        if r.returncode != 0 or not merges.is_file():
            print("BPE table training failed", flush=True)
            return None
    u16 = out_dir / f"{corpus.stem}.bpe.u16"
    if not u16.is_file() or u16.stat().st_mtime < corpus.stat().st_mtime:
        print(f"encoding {corpus} -> {u16} ...", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "encode_corpus.py"),
                            str(corpus), str(merges), str(u16)])
        if r.returncode != 0 or not u16.is_file():
            print("corpus encoding failed", flush=True)
            return None
    return u16


def parse_value(key: str, raw: str):
    if key == "arch":
        if raw not in ("tradition", "mix"):
            raise ValueError("arch must be tradition or mix")
        return raw
    if key == "dtype":
        if raw not in ("fp16", "bf16"):
            raise ValueError("dtype must be fp16 or bf16")
        return raw
    if key == "sample_after_save":
        v = raw.strip().lower()
        if v in ("true", "1", "yes", "on"):
            return True
        if v in ("false", "0", "no", "off"):
            return False
        raise ValueError("expected true or false")
    if key in ("data", "merges"):
        return raw
    if key in ("micro_batch", "grad_accum", "ctx_len", "warmup", "max_steps",
               "ckpt_every", "top_k", "sparse_warmup", "sparse_start", "sparse_topk"):
        v = int(raw)
        if key in ("warmup", "sparse_warmup", "top_k") and v < 0:
            raise ValueError("expected non-negative integer")
        if v <= 0:
            raise ValueError("expected positive integer")
        return v
    v = float(raw)
    if key in ("weight_decay", "top_p", "rep_pen") and v < 0:
        raise ValueError("expected non-negative number")
    if v <= 0 or key == "top_p" and v > 1:
        raise ValueError("expected positive number (top_p in [0,1])")
    if key == "rep_pen" and v < 1:
        raise ValueError("rep_pen must be >= 1")
    return v


def edit_params(cfg: dict):
    """Arrow-key field editor. The last entry returns to the main menu."""
    while True:
        items = [f"{k} = {cfg[k]}" for k in FIELDS] + ["<- back"]
        idx = select(items, "modify training params (Esc to save & back)")
        if idx is None or idx == len(FIELDS):
            return
        key = FIELDS[idx]
        if key in ("arch", "dtype", "sample_after_save"):
            if key == "arch":
                choices = ["tradition", "mix"]
            elif key == "dtype":
                choices = ["fp16", "bf16"]
            else:
                choices = ["true", "false"]
            cur = str(cfg[key]).lower() if key == "sample_after_save" else cfg[key]
            pick = select(choices, key, choices.index(cur))
            if pick is None:
                continue
            new = choices[pick]
        else:
            new = input(f"{key} [{cfg[key]}]: ").strip()
            if not new:
                continue
        try:
            cfg[key] = parse_value(key, new)
            save_cfg(cfg)
        except ValueError as e:
            print(f"invalid value: {e}")


def train_args(cfg: dict, resume: Path | None) -> list[str]:
    args = [
        "--arch", cfg["arch"],
        "--data", cfg["data"],
        "--micro-batch", str(cfg["micro_batch"]),
        "--grad-accum", str(cfg["grad_accum"]),
        "--ctx-len", str(cfg["ctx_len"]),
        "--lr", str(cfg["lr"]),
        "--min-lr", str(cfg["min_lr"]),
        "--warmup", str(cfg["warmup"]),
        "--max-steps", str(cfg["max_steps"]),
        "--weight-decay", str(cfg["weight_decay"]),
        "--grad-clip", str(cfg["grad_clip"]),
        "--ckpt-every", str(cfg["ckpt_every"]),
        "--sample-after-save" if cfg["sample_after_save"] else "--no-sample-after-save",
        "--dtype", cfg["dtype"],
    ]
    if cfg["arch"] == "mix":
        args += [
            "--sparse-warmup", str(cfg["sparse_warmup"]),
            "--sparse-start", str(cfg["sparse_start"]),
            "--sparse-topk", str(cfg["sparse_topk"]),
        ]
    if resume is not None:
        args += ["--resume", str(resume)]
    return args


def main():
    cfg = load_cfg()
    print(f"config: {CONFIG_PATH}  checkpoints: {peripheral.CKPT_PATH}  "
          f"tokenizer: {peripheral.TOKENIZER_PATH}", flush=True)
    items = [
        "Train from new (GPU, tradition or mix; bind tokenizer in output/advanceoutput)",
        "Train from checkpoint (output/advanceoutput/first.pth)",
        "Modify training params",
        "Reason (greedy generate from output/advanceoutput/first.pth)",
        "Exit",
    ]
    while True:
        sel = select(items, "minding GPU ")
        if sel is None or sel == 4:
            break
        try:
            if sel in (0, 1):
                corpus = pick_corpus(cfg)
                if corpus is None:
                    continue
                u16 = prepare_corpus(corpus, cfg)
                if u16 is None:
                    continue
                run_cfg = dict(cfg, data=str(u16))
            if sel == 0:
                peripheral.write_bound_tokenizer(cfg["merges"])
                train.main(train_args(run_cfg, None))
            elif sel == 1:
                if not peripheral.CKPT_PATH.is_file():
                    print("no checkpoint at output/advanceoutput/first.pth -- starting from new")
                    peripheral.write_bound_tokenizer(cfg["merges"])
                    train.main(train_args(run_cfg, None))
                    continue
                peripheral.check_bound_tokenizer()
                arch = peripheral.checkpoint_arch(peripheral.CKPT_PATH)
                if arch is None:
                    print("checkpoint has no arch field; aborting")
                    continue
                resume_cfg = dict(run_cfg, arch=arch)
                train.main(train_args(resume_cfg, peripheral.CKPT_PATH))
            elif sel == 2:
                edit_params(cfg)
            elif sel == 3:
                prompt = input("prompt (empty to cancel): ").strip()
                if not prompt:
                    continue
                s = input("max new tokens [80]: ").strip() or "80"
                max_new = int(s)
                peripheral.generate([
                    "--ckpt", str(peripheral.CKPT_PATH),
                    "--prompt", prompt,
                    "--max-new", str(max_new),
                    "--temperature", str(cfg["temperature"]),
                    "--top-k", str(cfg["top_k"]),
                    "--top-p", str(cfg["top_p"]),
                    "--rep-pen", str(cfg["rep_pen"]),
                ])
        except (ValueError, OSError, RuntimeError) as e:
            print(f"error: {e}", flush=True)


if __name__ == "__main__":
    main()
