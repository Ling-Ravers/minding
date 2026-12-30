"""GPU pretraining for minding (PyTorch cu13.5 / RTX50 series).

Two architecture presets, selected by `--arch`:
  tradition : all layers dense GQA (8Q/2KV) + SwiGLU FFN
  mix       : (2x sparse-retriever + 1x full dense GQA) x 5 + PCZ-FFN

The checkpoint at output/advanceoutput/first.pth embeds its bound BPE tokenizer and
FNV-1a fingerprint; resume/generate never rebuild the vocab.

Preloads pre-encoded BPE token ids (uint16 .bin produced by
`src/bin/encode_corpus.rs`) into RAM, trains in FP16 autocast (GradScaler,
or `--dtype bf16`) and saves resumable PyTorch checkpoints.

Example (run from repo root with the uv-managed gpu venv python):
  gpu/.venv/Scripts/python.exe gpu/train.py --arch mix --max-steps 5000
"""
import argparse
import time

import numpy as np
import torch

from core_forward import GPT, ARCH_PRESETS, set_triton
from core_backward import RET_LR_MULT, _StepLog, build_optimizer, lr_at, stage_at
from peripheral import checkpoint_tokenizer, load_bound_tokenizer, save_checkpoint


VOCAB_SIZE = 24576


class RamTokenBatcher:
    """Preload the whole .u16 corpus into RAM once, then fetch random windows
    through double-buffered pinned memory (async uint16 H2D, cast to int64 on GPU)."""

    def __init__(self, path: str, micro_batch: int, ctx_len: int, device: str = "cuda"):
        t0 = time.time()
        self.tokens_cpu = torch.from_numpy(np.fromfile(path, dtype=np.uint16))
        self.n_tokens = int(self.tokens_cpu.numel())
        self.micro_batch = micro_batch
        self.ctx_len = ctx_len
        self.device = device
        self.offsets = torch.arange(ctx_len + 1, dtype=torch.int64)
        self.is_cuda = device.startswith("cuda") and torch.cuda.is_available()
        self.bufs = [
            torch.empty((micro_batch, ctx_len + 1), dtype=torch.uint16, pin_memory=self.is_cuda)
            for _ in range(2)
        ]
        self.events = [torch.cuda.Event() for _ in range(2)] if self.is_cuda else [None, None]
        self.slot = 0
        print(f"corpus preloaded to RAM: {self.n_tokens:,} uint16 tokens "
              f"({self.tokens_cpu.numel() * 2 / 1024**2:.0f} MiB) in {time.time() - t0:.2f}s", flush=True)

    def next_batch(self) -> torch.Tensor:
        starts = torch.randint(0, self.n_tokens - self.ctx_len - 1, (self.micro_batch,))
        idx = starts[:, None] + self.offsets[None, :]
        s = self.slot
        if self.events[s] is not None:
            self.events[s].synchronize()
        self.bufs[s].copy_(self.tokens_cpu[idx])
        out = self.bufs[s].to(self.device, non_blocking=True).long()
        if self.events[s] is not None:
            self.events[s].record()
        self.slot = 1 - s
        return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCH_PRESETS), default="mix",
                    help="architecture preset: tradition (dense+SwiGLU) or mix (2x sparse + 1x full dense + PCZ)")
    ap.add_argument("--data", default="output/advanceoutput/corpus.bpe.u16",
                    help="encoded .u16 token stream (prepared by console.py)")
    ap.add_argument("--ctx-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=1.1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=5500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--sample-after-save", action=argparse.BooleanOptionalAction, default=True,
                    help="run a short greedy sample after each checkpoint save (default on)")
    ap.add_argument("--resume", default="", help="path to a .pt checkpoint to resume from")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16",
                    help="compute precision (default fp16, matches Rust engine FP16 inference)")
    ap.add_argument("--no-triton", action="store_true",
                    help="disable Triton fused kernels (fall back to PyTorch elementwise)")
    # Mix-only distillation schedule.
    ap.add_argument("--sparse-warmup", type=int, default=2000,
                    help="mix: step where dense-teacher distillation starts")
    ap.add_argument("--sparse-start", type=int, default=3500,
                    help="mix: step where top-k sparse main attention replaces dense")
    ap.add_argument("--sparse-topk", type=int, default=128,
                    help="mix: blocks selected per KV group in Stage C")
    args = ap.parse_args(argv)
    args.vocab = VOCAB_SIZE
    set_triton(not args.no_triton)

    torch.manual_seed(1145)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    state = None
    start_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        ckpt_arch = (state.get("args") or {}).get("arch")
        if ckpt_arch and ckpt_arch != args.arch:
            print(f"[note] checkpoint uses arch={ckpt_arch}, overriding --arch {args.arch}", flush=True)
            args.arch = ckpt_arch
        merges, fp = checkpoint_tokenizer(state)
        start_step = state.get("step", 0)
        if args.max_steps <= start_step:
            args.max_steps = start_step + max(500, args.max_steps // 10)
            print(f"checkpoint step={start_step} >= max_steps, auto-raise -> {args.max_steps}", flush=True)
    else:
        merges, fp = load_bound_tokenizer()

    model = GPT(arch=args.arch, vocab_size=args.vocab).to(device)
    p = ARCH_PRESETS[args.arch]
    print(f"arch={args.arch}  blocks={p['blocks']} d={p['d']} heads={p['heads']} "
          f"kv_heads={p['kv_heads']} dff={p['dff']} ffn={p['ffn_op']}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"model params: {n_params/1e6:.2f}M  device={device} ({dev_name})", flush=True)
    # Two independent loss graphs: LM CE updates the trunk, distillation CE
    # updates only the retrievers (mix only). Clip them separately so retriever
    # grad norm never rescales the trunk's gradients.
    ret_params = [p for n, p in model.named_parameters() if ".retriever." in n]
    ret_ids = {id(p) for p in ret_params}
    main_params = [p for p in model.parameters() if id(p) not in ret_ids]

    opt = build_optimizer(model, args.lr, args.weight_decay)
    amp_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.dtype == "fp16"))
    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        if "optim" in state and state["optim"] is not None:
            opt.load_state_dict(state["optim"])
        else:
            print("checkpoint has no optimizer state -> fresh AdamW optimizer", flush=True)
        if "scaler" in state and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        print(f"resumed from {args.resume} at step {start_step}", flush=True)
        del state

    batcher = RamTokenBatcher(args.data, args.micro_batch, args.ctx_len, device)
    print(f"corpus tokens: {batcher.n_tokens:,}  vocab={args.vocab}", flush=True)

    tokens_per_step = args.micro_batch * args.ctx_len * args.grad_accum
    t_start = time.time()
    model.train()

    for step in range(start_step, args.max_steps):
        lr = lr_at(step, args.lr, args.min_lr, args.warmup, args.max_steps)
        for g in opt.param_groups:
            g["lr"] = lr * RET_LR_MULT if g.get("ret_group") else lr
        stage = stage_at(step, args)

        opt.zero_grad(set_to_none=True)
        log_this_step = (step == start_step or (step + 1) % 10 == 0)
        acc = _StepLog(device, args.grad_accum, args.sparse_topk) if log_this_step else None
        for _ in range(args.grad_accum):
            batch_t = batcher.next_batch()
            x, y = batch_t[:, :-1], batch_t[:, 1:]
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                _, loss_lm = model(x, y, stage=stage, topk=args.sparse_topk)
                loss_ret = model.last_distill_loss
            # Separate backwards: loss_lm cannot reach the retriever through
            # integer top-k, and loss_ret is detached from the trunk.
            scaler.scale(loss_lm / args.grad_accum).backward()
            if loss_ret is not None:
                scaler.scale(loss_ret / args.grad_accum).backward()
            if acc is not None:
                acc.add(loss_lm, loss_ret, model.last_aux)

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(main_params, args.grad_clip)
        torch.nn.utils.clip_grad_norm_(ret_params, args.grad_clip)
        scaler.step(opt)
        scaler.update()

        if acc is not None:
            dt = time.time() - t_start
            done = step + 1 - start_step
            tps = tokens_per_step * done / max(dt, 1e-6)
            mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            aux_str = f"  ret_loss {acc.ret():.4f}" if acc.has_ret else ""
            if acc.aux is not None:
                aux_str += f"  recall@{args.sparse_topk} {acc.aux_val('recall'):.4f}"
            print(f"step {step+1:>6}  {stage:<7}  loss {acc.loss():.4f}  lr {lr:.2e}  "
                  f"{tps:>10.0f} tok/s  max_mem {mem_gb:.2f}GB{aux_str}", flush=True)

        if (step + 1) % args.ckpt_every == 0 or step + 1 == args.max_steps:
            save_checkpoint(step + 1, args, model, opt, scaler, merges, fp)


if __name__ == "__main__":
    main()
