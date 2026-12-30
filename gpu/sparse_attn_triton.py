"""Block-sparse FlashAttention for Stage C sparse retrieval attention.

The PyTorch path masked the full [B,HQ,T,T] score tensor per (batch, KV head),
forcing SDPA onto the math backend and doing full O(T^2) work even though only
128 of 512 blocks are selected. These kernels skip any 32-token KV tile whose
16 two-token blocks are unselected for every query row in the tile, keeping
exact softmax semantics (unselected tokens never enter the denominator).
"""
import math

import torch
import triton
import triton.language as tl

HAS_TRITON = True
NEG = tl.constexpr(-1e9)


@triton.jit
def _bsa_fwd(Q, K, V, SEL, O, M, L,
             T, NB, SCALE,
             HQ: tl.constexpr, HKV: tl.constexpr, HG: tl.constexpr,
             D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HQ
    hq = pid_bh % HQ
    hkv = hq // HG
    offs_m = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, BD)
    dmask = rd[None, :] < D
    q = tl.load(Q + ((b * HQ + hq) * T + offs_m[:, None]) * D + rd[None, :],
                mask=(offs_m[:, None] < T) & dmask, other=0.0)
    sel_base = SEL + (b * HKV + hkv) * T * NB
    k_base = K + (b * HKV + hkv) * T * D
    v_base = V + (b * HKV + hkv) * T * D

    m_i = tl.full((BM,), -1e10, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)

    for start in range(0, T, BC):
        j = start + tl.arange(0, BC)
        bb = (start // 4) + tl.arange(0, BC // 4)
        if _bsa_tile_skip(sel_base, offs_m, bb, T, NB):
            k = tl.load(k_base + j[:, None] * D + rd[None, :],
                        mask=(j[:, None] < T) & dmask, other=0.0)
            v = tl.load(v_base + j[:, None] * D + rd[None, :],
                        mask=(j[:, None] < T) & dmask, other=0.0)
            s = tl.dot(q, tl.trans(k)) * SCALE
            sel_tok = tl.load(sel_base + offs_m[:, None] * NB + (j // 4)[None, :],
                              mask=(offs_m[:, None] < T) & (j[None, :] < T), other=0)
            valid = sel_tok & (j[None, :] <= offs_m[:, None]) & (j[None, :] < T)
            s = tl.where(valid, s, NEG)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_new

    o = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
    # O laid out [B, T, HQ, D] for direct consumption by the next linear layer.
    tl.store(O + ((b * T + offs_m[:, None]) * HQ + hq) * D + rd[None, :],
             o.to(tl.float16), mask=(offs_m[:, None] < T) & dmask)
    tl.store(M + (b * HQ + hq) * T + offs_m, m_i, mask=offs_m < T)
    tl.store(L + (b * HQ + hq) * T + offs_m, l_i, mask=offs_m < T)


@triton.jit
def _bsa_tile_skip(sel_base, offs_m, bb, T, NB):
    """Cheap skip test: 8 four-token blocks x BM query rows."""
    seg = tl.load(sel_base + offs_m[:, None] * NB + bb[None, :],
                  mask=(offs_m[:, None] < T) & (bb[None, :] < NB), other=0)
    return tl.sum(seg.to(tl.int32)) > 0


@triton.jit
def _bsa_pds(q, k, v, do, sel_base, offs_m, j, T, NB, SCALE, mi, li, delta):
    """Attention probabilities and dS for one KV tile. Shared by bwd_dq and
    bwd_dkv: identical formula, only the gradient destination differs."""
    s = tl.dot(q, tl.trans(k)) * SCALE
    sel_tok = tl.load(sel_base + offs_m[:, None] * NB + (j // 4)[None, :],
                      mask=(offs_m[:, None] < T) & (j[None, :] < T), other=0)
    valid = sel_tok & (j[None, :] <= offs_m[:, None]) & (j[None, :] < T)
    s = tl.where(valid, s, NEG)
    p = tl.where(offs_m[:, None] < T,
                 tl.exp(s - mi[:, None]) / li[:, None], 0.0)
    dp = tl.dot(do, tl.trans(v))
    ds = p * (dp - delta[:, None]) * SCALE
    return p, ds


@triton.jit
def _bsa_bwd_dq(Q, K, V, SEL, O, DO, M, L, DQ,
                T, NB, SCALE,
                HQ: tl.constexpr, HKV: tl.constexpr, HG: tl.constexpr,
                D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HQ
    hq = pid_bh % HQ
    hkv = hq // HG
    offs_m = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, BD)
    dmask = rd[None, :] < D
    q = tl.load(Q + ((b * HQ + hq) * T + offs_m[:, None]) * D + rd[None, :],
                mask=(offs_m[:, None] < T) & dmask, other=0.0)
    do = tl.load(DO + ((b * T + offs_m[:, None]) * HQ + hq) * D + rd[None, :],
                 mask=(offs_m[:, None] < T) & dmask, other=0.0)
    o = tl.load(O + ((b * T + offs_m[:, None]) * HQ + hq) * D + rd[None, :],
                mask=(offs_m[:, None] < T) & dmask, other=0.0)
    mi = tl.load(M + (b * HQ + hq) * T + offs_m, mask=offs_m < T, other=0.0)
    li = tl.load(L + (b * HQ + hq) * T + offs_m, mask=offs_m < T, other=1.0)
    li = tl.where(li > 0.0, li, 1.0)
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    sel_base = SEL + (b * HKV + hkv) * T * NB
    k_base = K + (b * HKV + hkv) * T * D
    v_base = V + (b * HKV + hkv) * T * D
    dq = tl.zeros((BM, BD), tl.float32)

    for start in range(0, T, BC):
        j = start + tl.arange(0, BC)
        bb = (start // 4) + tl.arange(0, BC // 4)
        if _bsa_tile_skip(sel_base, offs_m, bb, T, NB):
            k = tl.load(k_base + j[:, None] * D + rd[None, :],
                        mask=(j[:, None] < T) & dmask, other=0.0)
            v = tl.load(v_base + j[:, None] * D + rd[None, :],
                        mask=(j[:, None] < T) & dmask, other=0.0)
            p, ds = _bsa_pds(q, k, v, do, sel_base, offs_m, j, T, NB, SCALE, mi, li,
                             delta)
            dq += tl.dot(ds.to(tl.float16), k)

    tl.store(DQ + ((b * HQ + hq) * T + offs_m[:, None]) * D + rd[None, :],
             dq.to(tl.float16), mask=(offs_m[:, None] < T) & dmask)


@triton.jit
def _bsa_bwd_dkv(Q, K, V, SEL, O, DO, M, L, DK, DV,
                 T, NB, SCALE,
                 HQ: tl.constexpr, HKV: tl.constexpr, HG: tl.constexpr,
                 D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HKV
    hkv = pid_bh % HKV
    j = pid_n * BC + tl.arange(0, BC)
    rd = tl.arange(0, BD)
    dmask = rd[None, :] < D
    k = tl.load(K + ((b * HKV + hkv) * T + j[:, None]) * D + rd[None, :],
                mask=(j[:, None] < T) & dmask, other=0.0)
    v = tl.load(V + ((b * HKV + hkv) * T + j[:, None]) * D + rd[None, :],
                mask=(j[:, None] < T) & dmask, other=0.0)
    sel_base = SEL + (b * HKV + hkv) * T * NB
    bb = pid_n * (BC // 4) + tl.arange(0, BC // 4)
    dk = tl.zeros((BC, BD), tl.float32)
    dv = tl.zeros((BC, BD), tl.float32)

    for h in tl.static_range(HG):
        hq = hkv * HG + h
        for sm in range(0, T, BM):
            offs_m = sm + tl.arange(0, BM)
            if _bsa_tile_skip(sel_base, offs_m, bb, T, NB):
                q = tl.load(Q + ((b * HQ + hq) * T + offs_m[:, None]) * D + rd[None, :],
                            mask=(offs_m[:, None] < T) & dmask, other=0.0)
                do = tl.load(DO + ((b * T + offs_m[:, None]) * HQ + hq) * D + rd[None, :],
                             mask=(offs_m[:, None] < T) & dmask, other=0.0)
                o = tl.load(O + ((b * T + offs_m[:, None]) * HQ + hq) * D + rd[None, :],
                            mask=(offs_m[:, None] < T) & dmask, other=0.0)
                mi = tl.load(M + (b * HQ + hq) * T + offs_m, mask=offs_m < T, other=0.0)
                li = tl.load(L + (b * HQ + hq) * T + offs_m, mask=offs_m < T, other=1.0)
                li = tl.where(li > 0.0, li, 1.0)
                delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
                p, ds = _bsa_pds(q, k, v, do, sel_base, offs_m, j, T, NB, SCALE, mi, li,
                                 delta)
                dk += tl.dot(tl.trans(ds.to(tl.float16)), q)
                dv += tl.dot(tl.trans(p.to(tl.float16)), do)

    tl.store(DK + ((b * HKV + hkv) * T + j[:, None]) * D + rd[None, :],
             dk.to(tl.float16), mask=(j[:, None] < T) & dmask)
    tl.store(DV + ((b * HKV + hkv) * T + j[:, None]) * D + rd[None, :],
             dv.to(tl.float16), mask=(j[:, None] < T) & dmask)


class _BlockSparseAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sel, topk):
        # q/k/v: [B,H,T,DH] fp16; sel: [B,HKV,T,NB] bool
        b, hq, t, dh = q.shape
        hkv = k.shape[1]
        nb = sel.shape[-1]
        o = torch.empty((b, t, hq, dh), device=q.device, dtype=q.dtype)
        m = torch.empty((b, hq, t), device=q.device, dtype=torch.float32)
        l = torch.empty((b, hq, t), device=q.device, dtype=torch.float32)
        bd = triton.next_power_of_2(dh)
        BM, BC = 32, 32
        grid = (triton.cdiv(t, BM), b * hq)
        _bsa_fwd[grid](q, k, v, sel, o, m, l,
                       t, nb, 1.0 / math.sqrt(dh),
                       HQ=hq, HKV=hkv, HG=hq // hkv, D=dh, BD=bd, BM=BM, BC=BC,
                       num_warps=4)
        ctx.save_for_backward(q, k, v, sel, o, m, l)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, sel, o, m, l = ctx.saved_tensors
        b, hq, t, dh = q.shape
        hkv = k.shape[1]
        nb = sel.shape[-1]
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        do = do.contiguous()
        bd = triton.next_power_of_2(dh)
        BM, BC = 32, 32
        _bsa_bwd_dq[(triton.cdiv(t, BM), b * hq)](
            q, k, v, sel, o, do, m, l, dq,
            t, nb, 1.0 / math.sqrt(dh),
            HQ=hq, HKV=hkv, HG=hq // hkv, D=dh, BD=bd, BM=BM, BC=BC, num_warps=4)
        _bsa_bwd_dkv[(triton.cdiv(t, BC), b * hkv)](
            q, k, v, sel, o, do, m, l, dk, dv,
            t, nb, 1.0 / math.sqrt(dh),
            HQ=hq, HKV=hkv, HG=hq // hkv, D=dh, BD=bd, BM=BM, BC=BC, num_warps=4)
        return dq, dk, dv, None, None


def block_sparse_attention_t(q, k, v, sel):
    """Exact block-sparse attention from [B,HKV,T,NB] bool selection table."""
    return _BlockSparseAttentionFn.apply(q, k, v, sel, 0)
