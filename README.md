# minding

A personal playground for learning and poking at Transformer architectures.
The core ideas are not in this repository — this is mostly the scaffolding I
used to try them out and keep notes on what worked and what did not.

## Why this exists

I created this repo as a learning record, not as a serious research project.
There are no benchmark claims, no carefully tuned baselines, and no paper
behind it. Two branches, both kept small on purpose:

- `master` — a plain CPU baseline (Rust, f32, SGD, char-level tokenizer).
- `advance` — a GPU PyTorch backend driven by a small Python console
  (`gpu/console.py`), with two architecture presets (`tradition` and `mix`) and
  a fixed BPE tokenizer.

## Environment

Developed on Windows with:

- Rust 1.99 (edition 2024)
- Python 3.14, PyTorch 2.16 + CUDA 13.5, NumPy, `triton-windows`
- An NVIDIA RTX 50-series GPU (needed only for `advance`)

The Python environment for `advance` is managed by [uv](https://docs.astral.sh/uv/):
its dependencies are declared in `gpu/pyproject.toml` and pinned in `gpu/uv.lock`
on that branch, and `uv sync` builds `gpu/.venv` from them (`gpu/.venv` is not
tracked and not shipped in release archives — it is several GB).

## Usage

```bash
cargo run --offline --bin minding
```

The menu lets you start a new run, resume from the latest checkpoint, edit
training parameters, or generate text. Artifacts go to `output/cpuoutput`
(`master`) or `output/advanceoutput` (`advance`).

Corpus text goes into `dataset/` (plain `.txt` files; only an empty placeholder
is tracked there). On a new or resume run the console lists the `.txt` files in
`dataset/` and asks which one to use; if there is none it says so and returns
to the menu. The pick, and any edit made via "Modify training params", is
written to `train_config.txt` and reloaded at startup, so the next launch uses
it; set `data_set_dir` back to `dataset` (or delete `train_config.txt`) to pick
again. On `advance`, the BPE table and the encoded `.u16` stream are generated
automatically when missing, so no manual `tools/` step is needed.

You can also call the GPU backend directly (from `gpu/`, after `uv sync`):

```bash
uv run main.py train --help
```

## Notes

- [`core.md`](core.md) — my notes on how the classic dense Transformer in
  `master` works, from next-token prediction to the forward and backward equations.

## Disclaimer

Personal experiment, provided as is, with no warranty and no promise of
maintenance. Not for production use, and nothing here should be treated as
reproducible research. You are responsible for the data you feed it and the
checkpoints you produce.

**No pull requests, please** — my understanding of AI is still shallow and I have not had systematic training; as a student I also have no time to review PRs. Thanks for reading.
