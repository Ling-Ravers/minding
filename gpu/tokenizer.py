"""Pure-Python reader for the fixed Byte-level BPE merge table trained by
`tools/train_bpe.py` (default `output/advanceoutput/bpe_merges.txt`,
format `minding-bpe-v1`).

Rules mirror `master`'s Tokenizer exactly:
  - ids: 0=<|bos|>, 1=<|eos|>, 2..257 bytes, 258+r = merge r
  - separators (is_sep) form their own pre-tokens; non-separator runs are cut
    every 256 bytes
  - greedy lowest-rank BPE merge inside each pre-token
Used for prompt encoding / output decoding on the GPU side.
"""
from pathlib import Path

BOS = "<|bos|>"
EOS = "<|eos|>"
BOS_ID = 0
EOS_ID = 1
FIRST_BYTE_ID = 2
BASE = 258
CHUNK_MAX = 256

_EXTRA_SEPS = set("，。！？、；：,.!?;:（）()《》「」『』[]【】\"'<>")


def is_sep(c: str) -> bool:
    return c in _EXTRA_SEPS or c.isspace()


class BPETokenizer:
    def __init__(self, merges_path: str | Path = "output/advanceoutput/bpe_merges.txt"):
        self._load_text(Path(merges_path).read_text(encoding="utf-8"))

    @classmethod
    def from_text(cls, merges_text: str) -> "BPETokenizer":
        """Build the tokenizer from a checkpoint-bound merge table."""
        tok = cls.__new__(cls)
        tok._load_text(merges_text)
        return tok

    def _load_text(self, text: str):
        lines = text.splitlines()
        assert lines[0].strip() == "minding-bpe-v1", f"bad tag: {lines[0]}"
        self.vocab_size = int(lines[1].strip())
        self.ranks: dict[tuple[int, int], int] = {}
        self.id_to_bytes: list[bytes] = [BOS.encode(), EOS.encode()] + [bytes([b]) for b in range(256)]
        for r, line in enumerate(lines[2:]):
            line = line.strip()
            if not line:
                continue
            a, b = map(int, line.split())
            self.ranks[(a, b)] = r
            self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])
        assert len(self.id_to_bytes) == self.vocab_size

    def _encode_pretoken(self, ids: list[int]) -> list[int]:
        while len(ids) > 1:
            best_rank = None
            best_pos = -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = i
            if best_rank is None:
                break
            ids[best_pos] = BASE + best_rank
            del ids[best_pos + 1]
        return ids

    def _encode_segment(self, seg: str) -> list[int]:
        out: list[int] = []
        buf: list[int] = []
        for c in seg:
            if is_sep(c):
                if buf:
                    out.extend(self._encode_pretoken(buf))
                    buf = []
                out.extend(self._encode_pretoken([b + 2 for b in c.encode("utf-8")]))
            else:
                buf.extend(b + 2 for b in c.encode("utf-8"))
                if len(buf) >= CHUNK_MAX:
                    out.extend(self._encode_pretoken(buf))
                    buf = []
        if buf:
            out.extend(self._encode_pretoken(buf))
        return out

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        rest = text
        while rest:
            idx = rest.find("<")
            if idx == -1:
                ids.extend(self._encode_segment(rest))
                break
            ids.extend(self._encode_segment(rest[:idx]))
            if rest[idx:].startswith(BOS):
                ids.append(BOS_ID)
                rest = rest[idx + len(BOS):]
            elif rest[idx:].startswith(EOS):
                ids.append(EOS_ID)
                rest = rest[idx + len(EOS):]
            else:
                ids.append(FIRST_BYTE_ID + ord("<"))
                rest = rest[idx + 1:]
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.id_to_bytes[i] for i in ids if 0 <= i < len(self.id_to_bytes))
        return raw.decode("utf-8", errors="replace")
