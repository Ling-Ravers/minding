"""Triton fused SwiGLU elementwise forward/backward for the production MLP.

F.silu(a) * b creates two [B*T, dff] fp16 intermediates in forward (silu(a)
and the product) and reads/writes comparable buffers in backward. One kernel
each side halves that traffic and removes two launches per layer.
"""
import torch
import triton
import triton.language as tl

HAS_TRITON = True


@triton.jit
def _swiglu_fwd(A, B, H, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    a = tl.load(A + off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + off, mask=mask, other=0.0).to(tl.float32)
    s = a / (1.0 + tl.exp(-a))
    tl.store(H + off, (s * b).to(tl.float16), mask=mask)


@triton.jit
def _swiglu_bwd(A, B, DH, DA, DB, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    a = tl.load(A + off, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + off, mask=mask, other=0.0).to(tl.float32)
    dh = tl.load(DH + off, mask=mask, other=0.0).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp(-a))
    silu = a * s
    tl.store(DA + off, (dh * b * s * (1.0 + a * (1.0 - s))).to(tl.float16), mask=mask)
    tl.store(DB + off, (dh * silu).to(tl.float16), mask=mask)


class _SwigluFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        a = a.contiguous()
        b = b.contiguous()
        h = torch.empty_like(a)
        n = a.numel()
        BLOCK = 1024
        _swiglu_fwd[(triton.cdiv(n, BLOCK),)](a, b, h, n, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(a, b)
        return h

    @staticmethod
    def backward(ctx, dh):
        a, b = ctx.saved_tensors
        dh = dh.contiguous()
        da = torch.empty_like(a)
        db = torch.empty_like(b)
        n = a.numel()
        BLOCK = 1024
        _swiglu_bwd[(triton.cdiv(n, BLOCK),)](a, b, dh, da, db, n,
                                              BLOCK=BLOCK, num_warps=4)
        return da, db


def swiglu_mul_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _SwigluFn.apply(a, b)
