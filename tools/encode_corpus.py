"""Offline corpus pre-encoder (pure Python).

Encodes a text corpus with the fixed BPE tokenizer into a flat uint16
little-endian token id stream (vocab 24576 < 65536 fits in u16).

Run:
  gpu/.venv/Scripts/python.exe tools/encode_corpus.py [corpus_txt_or_dataset] \
      [merges] [out_u16]
Defaults: first .txt in dataset/, output/advanceoutput/bpe_merges.txt,
output/advanceoutput/<corpus>.bpe.u16.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gpu"))
from tokenizer import BPETokenizer  # noqa: E402


def resolve_input(path: Path) -> Path:
    if path.is_dir():
        files = sorted(path.glob("*.txt"))
        if not files:
            raise SystemExit(f"no .txt corpus found in {path}")
        return files[0]
    return path


def main():
    t0 = time.time()
    input_path = resolve_input(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset"))
    merges_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("output/advanceoutput/bpe_merges.txt")
    output_path = (Path(sys.argv[3]) if len(sys.argv) > 3
                   else Path("output/advanceoutput") / f"{input_path.stem}.bpe.u16")

    tok = BPETokenizer(merges_path)
    assert tok.vocab_size <= 65535, "vocab too large for u16"
    print(f"loaded BPE vocab {tok.vocab_size}", flush=True)

    chunks = []
    total_lines = 0
    with input_path.open("rb") as f:
        for raw in f:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            ids = tok.encode(line)
            if ids:
                chunks.append(np.asarray(ids, dtype="<u2"))
            total_lines += 1
            if total_lines % 200_000 == 0:
                print(f"lines {total_lines}  elapsed {time.time()-t0:.1f}s", flush=True)
    arr = np.concatenate(chunks) if chunks else np.empty(0, dtype="<u2")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(output_path)
    print(f"wrote {output_path} : {arr.size} tokens ({arr.nbytes} bytes) "
          f"in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
