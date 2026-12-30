"""Core backward / optimizer / schedule helpers for GPU training.

Mirrors src/core_backward.rs on master: separate from the training loop in
train.py so the parameter grouping, LR schedule and loss accumulation stay
in one place.
"""
import math

import torch

from core_forward import GPT


RET_LR_MULT = 0.5  # retriever lr = main lr * 0.5, follows the same cosine schedule


def _param_groups(model: GPT, weight_decay: float):
    """Split trainable params into (decay, no_decay, retriever): matrices decay,
    1-D gammas/scalars do not, matching the CPU baseline convention.
    Retriever Wq_r/Wk_r run at a smaller LR and never decay."""
    decay, no_decay, ret = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".retriever." in n:
            ret.append(p)
        elif p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return decay, no_decay, ret


def build_optimizer(model: GPT, lr: float, weight_decay: float):
    decay, no_decay, ret = _param_groups(model, weight_decay)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
        {"params": ret, "weight_decay": 0.0, "ret_group": True},
    ]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    opt.param_groups[2]["lr"] = lr * RET_LR_MULT
    return opt


def lr_at(step: int, peak: float, min_lr: float, warmup: int, total: int) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak - min_lr) * coeff


def stage_at(step: int, args) -> str:
    """Mix-only three-stage schedule: A dense, B dense + distill, C sparse + distill.
    Tradition has no retriever and always runs the dense stage."""
    if args.arch == "tradition" or args.sparse_warmup <= 0:
        return "dense"
    if step < args.sparse_warmup:
        return "dense"
    return "distill" if step < args.sparse_start else "sparse"


class _StepLog:
    """Accumulate per-micro-batch losses on GPU; .item() is deferred to the print."""
    def __init__(self, device, grad_accum: int, topk: int):
        self.grad_accum = grad_accum
        self.topk = topk
        self.loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        self.ret_sum = torch.zeros((), device=device, dtype=torch.float32)
        self.has_ret = False
        self.aux = None

    def add(self, loss_lm, loss_ret, last_aux):
        self.loss_sum += loss_lm.detach().float() / self.grad_accum
        if loss_ret is not None:
            self.has_ret = True
            self.ret_sum += loss_ret.detach().float() / self.grad_accum
        if last_aux is not None:
            if self.aux is None:
                self.aux = {k: torch.zeros((), device=self.loss_sum.device) for k in last_aux}
            for k in self.aux:
                self.aux[k] += last_aux[k].detach().float() / self.grad_accum

    def aux_val(self, key: str) -> float:
        return float(self.aux[key].item())

    def loss(self) -> float:
        return float(self.loss_sum.item())

    def ret(self) -> float:
        return float(self.ret_sum.item())
