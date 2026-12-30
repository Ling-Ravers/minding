# minding

A personal playground for learning and poking at Transformer architectures.
The core ideas are not in this repository — this is mostly the scaffolding I
used to try them out and keep notes on what worked and what did not.

## Why this exists

I created this repo as a learning record, not as a serious research project.
There are no benchmark claims, no carefully tuned baselines, and no paper
behind it. Two branches, both kept small on purpose:

- `master` — a plain CPU baseline in Rust.
- `advance` — a pure-Python GPU training/inference playground with two
  architecture presets (`tradition` and `mix`) and a fixed BPE tokenizer.

## Environment

Developed on Windows with:

- Python 3.14, PyTorch 2.16 + CUDA 13.5, NumPy, `triton-windows`
- An NVIDIA RTX 50-series GPU
- [uv](https://docs.astral.sh/uv/) for the Python environment

No Rust toolchain is needed on this branch. The dependencies are declared in
`gpu/pyproject.toml` and pinned in `gpu/uv.lock`; `uv sync` builds `gpu/.venv`
from them (`gpu/.venv` itself is not tracked and not shipped, it is several GB).

## Usage

```bash
cd gpu
uv sync
uv run console.py
```

`uv sync` only needs to be run again when `pyproject.toml` or `uv.lock` change.

The menu lets you start a new run, resume from the latest checkpoint, edit
training parameters, or generate text.

Corpus text goes into `dataset/` (plain `.txt` files; only an empty placeholder
is tracked there). Everything generated — the BPE table, the encoded `.u16`
stream, `tokenizer.bin`, and checkpoints — lives in `output/advanceoutput/`.

When you choose a new or resume run, the console lists the `.txt` files in
`dataset/`; picking one saves the choice and returns to the menu, and the next
new/resume run uses it. The BPE table and the encoded `.u16` stream are
generated automatically when missing, so no manual `tools/` step is needed.
To switch corpus, set `data` back to `dataset` in `gpu/train_config.json`.

Or call the GPU backend directly (from `gpu/`):

```bash
uv run main.py train --help
```

## Notes

- [`core.md`](https://github.com/Ling-Ravers/minding/blob/master/core.md) — my
  notes on how the classic dense Transformer works, from next-token prediction
  to the forward and backward equations (lives on `master`).
- [`advance.md`](advance.md) — what this branch is and what the two new
  mechanisms do.
- [`advance_impl.md`](advance_impl.md) — their implementation, PCZ vs SwiGLU
  numbers, limitations, and disclaimer.

## Disclaimer

Personal experiment, provided as is, with no warranty and no promise of
maintenance. Not for production use, and nothing here should be treated as
reproducible research. You are responsible for the data you feed it and the
checkpoints you produce.

**No pull requests, please** — my understanding of AI is still shallow and I have not had systematic training; as a student I also have no time to review PRs. Thanks for reading.
