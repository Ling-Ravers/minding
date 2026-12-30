"""Offline Byte-level BPE trainer (pure Python, stdlib only).

Produces output/advanceoutput/bpe_merges.txt in the format loaded by
gpu/tokenizer.py:
  line 1: "minding-bpe-v1"
  line 2: V (24576)
  then V-258 lines "<a> <b>" in rank order; new id = 258 + rank.

Run: gpu/.venv/Scripts/python.exe tools/train_bpe.py [source_txt_or_dataset] [out_merges]
(console.py runs this automatically when the BPE table is missing).
"""
import heapq
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gpu"))
from tokenizer import is_sep  # noqa: E402

SRC = Path("dataset")
OUT = Path("output/advanceoutput/bpe_merges.txt")
VOCAB_SIZE = 24576
BASE = 258
NUM_MERGES = VOCAB_SIZE - BASE
CHUNK_MAX = 256
SAMPLE_BYTES = 64 * 1024 * 1024


def pretokens(seg: str) -> list[list[int]]:
    out, buf = [], []
    for c in seg:
        if is_sep(c):
            if buf:
                out.append(buf)
                buf = []
            out.append([b + 2 for b in c.encode("utf-8")])
        else:
            buf.extend(b + 2 for b in c.encode("utf-8"))
            if len(buf) >= CHUNK_MAX:
                out.append(buf)
                buf = []
    if buf:
        out.append(buf)
    return out


def local_pairs(w: list[int]) -> dict[tuple[int, int], int]:
    m: dict[tuple[int, int], int] = defaultdict(int)
    for i in range(len(w) - 1):
        m[(w[i], w[i + 1])] += 1
    return m


class Trainer:
    def __init__(self, freqs: dict[tuple[int, ...], int]):
        self.seqs: list[list[int]] = []
        self.freq: list[int] = []
        self.id_of: dict[tuple[int, ...], int] = {}
        self.pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        self.pair_seqs: dict[tuple[int, int], set[int]] = defaultdict(set)
        for w, f in freqs.items():
            idx = self.seq_id(list(w))
            self.freq[idx] = f
        for idx in range(len(self.seqs)):
            if self.freq[idx]:
                self.add_seq(idx)

    def seq_id(self, w: list[int]) -> int:
        key = tuple(w)
        i = self.id_of.get(key)
        if i is not None:
            return i
        i = len(self.seqs)
        self.seqs.append(w)
        self.freq.append(0)
        self.id_of[key] = i
        return i

    def add_seq(self, idx: int):
        f = self.freq[idx]
        if not f:
            return
        for p, occ in local_pairs(self.seqs[idx]).items():
            self.pair_counts[p] += occ * f
            self.pair_seqs[p].add(idx)

    def merge(self, a: int, b: int, rank: int) -> set[tuple[int, int]]:
        new_id = BASE + rank
        p0 = (a, b)
        affected = self.pair_seqs.pop(p0, set())
        self.pair_counts.pop(p0, None)
        dirty: set[tuple[int, int]] = set()
        for idx in affected:
            f = self.freq[idx]
            if not f:
                continue
            old_w = self.seqs[idx]
            for p, occ in local_pairs(old_w).items():
                if p == p0:
                    continue
                c = self.pair_counts.get(p, 0) - occ * f
                if c <= 0:
                    self.pair_counts.pop(p, None)
                    self.pair_seqs.pop(p, None)
                else:
                    self.pair_counts[p] = c
                    self.pair_seqs[p].discard(idx)
                dirty.add(p)
            nw = []
            i = 0
            while i < len(old_w):
                if i + 1 < len(old_w) and old_w[i] == a and old_w[i + 1] == b:
                    nw.append(new_id)
                    i += 2
                else:
                    nw.append(old_w[i])
                    i += 1
            self.freq[idx] = 0
            j = self.seq_id(nw)
            self.freq[j] += f
            for np, occ in local_pairs(self.seqs[j]).items():
                self.pair_counts[np] += occ * f
                self.pair_seqs[np].add(j)
                dirty.add(np)
        return dirty


def resolve_src(src: Path) -> Path:
    if src.is_dir():
        files = sorted(src.glob("*.txt"))
        if not files:
            raise SystemExit(f"no .txt corpus found in {src}")
        return files[0]
    return src


def main(src: Path = SRC, out: Path = OUT):
    t0 = time.time()
    src = resolve_src(src)
    print(f"reading corpus sample from {src} ...", flush=True)
    raw = src.read_bytes()[:SAMPLE_BYTES * 2]
    text = raw.decode("utf-8", errors="replace")
    freqs: dict[tuple[int, ...], int] = defaultdict(int)
    consumed = 0
    for doc in text.split("<|eos|>"):
        doc = doc.replace("<|bos|>", "")
        consumed += len(doc.encode("utf-8"))
        for pt in pretokens(doc):
            freqs[tuple(pt)] += 1
        if consumed >= SAMPLE_BYTES:
            break
    print(f"unique pretokens: {len(freqs)}, load {time.time()-t0:.1f}s", flush=True)

    tr = Trainer(freqs)
    heap = [(-c, p) for p, c in tr.pair_counts.items() if c > 0]
    heapq.heapify(heap)
    print(f"built index in {time.time()-t0:.1f}s, pairs={len(tr.pair_counts)}", flush=True)

    merges = []
    for rank in range(NUM_MERGES):
        if not heap:
            raise SystemExit(
                f"corpus too small for vocab {VOCAB_SIZE}: stopped at {len(merges)} merges")
        while True:
            neg_c, p = heapq.heappop(heap)
            c = -neg_c
            if tr.pair_counts.get(p) == c and c > 0:
                break
        merges.append(p)
        for op in tr.merge(p[0], p[1], rank):
            cnt = tr.pair_counts.get(op, 0)
            if cnt > 0:
                heapq.heappush(heap, (-cnt, op))
        if (rank + 1) % 2000 == 0:
            print(f"merge {rank+1}/{NUM_MERGES}  {time.time()-t0:.1f}s  "
                  f"pairs={len(tr.pair_counts)}", flush=True)

    body = "\n".join(f"{a} {b}" for a, b in merges)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"minding-bpe-v1\n{VOCAB_SIZE}\n{body}\n", encoding="utf-8")
    print(f"wrote {out} ({len(merges)} merges) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    main(src, out)
