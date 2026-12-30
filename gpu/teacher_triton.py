"""Triton fused dense-teacher block probabilities (4-token blocks).

Replaces the fp32 [B, HQ, T, T] score matrix with a two-pass online-softmax
kernel over 4-token key blocks. Every query row is normalized across all legal
tokens j<=i, then 4 adjacent token probabilities are summed into block
probabilities; since every legal token belongs to exactly one legal block
(4b <= i), the block distribution already sums to 1 and needs no second mask.
Q/K stay in fp16, accumulation and output are fp32.
"""
import math

import torch
import triton
import triton.language as tl

HAS_TRITON = True


@triton.jit
def _teacher_one(q, k_base, offs_m, j, offs_d, T, D, SCALE):
    """Causal score s_j for token column j (masked to -1e10 when j > i or j >= T)."""
    kk = tl.load(k_base + j[:, None] * D + offs_d[None, :],
                 mask=(j[:, None] < T) & (offs_d[None, :] < D), other=0.0)
    s = tl.dot(q, tl.trans(kk)) * SCALE
    return tl.where((j[None, :] <= offs_m[:, None]) & (j[None, :] < T), s, -1e10)


@triton.jit
def _teacher_tile_scores(q, k_base, offs_m, nb, offs_d, T, D, SCALE):
    """Scores of the 4-token block 4b..4b+3."""
    j0 = 4 * nb
    s0 = _teacher_one(q, k_base, offs_m, j0, offs_d, T, D, SCALE)
    s1 = _teacher_one(q, k_base, offs_m, j0 + 1, offs_d, T, D, SCALE)
    s2 = _teacher_one(q, k_base, offs_m, j0 + 2, offs_d, T, D, SCALE)
    s3 = _teacher_one(q, k_base, offs_m, j0 + 3, offs_d, T, D, SCALE)
    return s0, s1, s2, s3


@triton.jit
def _teacher_pblk_kernel(
    Q, K, P,
    T, NB, SCALE,
    HQ: tl.constexpr, HKV: tl.constexpr, HG: tl.constexpr,
    D: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HQ
    hq = pid_bh % HQ
    hkv = hq // HG

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, BD)
    q = tl.load(Q + ((b * HQ + hq) * T + offs_m[:, None]) * D + offs_d[None, :],
                mask=(offs_m[:, None] < T) & (offs_d[None, :] < D), other=0.0)
    k_base = K + (b * HKV + hkv) * T * D

    # Causal extent: block nb is legal iff 4*nb <= max row of this query tile.
    nblim = tl.minimum(NB, ((pid_m * BM + BM - 1) // 4) + 1)
    m_i = tl.full((BM,), -1e10, tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    for start in range(0, nblim, BC):
        nb = start + tl.arange(0, BC)
        s0, s1, s2, s3 = _teacher_tile_scores(q, k_base, offs_m, nb, offs_d, T, D, SCALE)
        m_new = tl.maximum(m_i, tl.maximum(tl.maximum(tl.max(s0, 1), tl.max(s1, 1)),
                                           tl.maximum(tl.max(s2, 1), tl.max(s3, 1))))
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(
            tl.exp(s0 - m_new[:, None]) + tl.exp(s1 - m_new[:, None])
            + tl.exp(s2 - m_new[:, None]) + tl.exp(s3 - m_new[:, None]), 1)
        m_i = m_new

    # Pass 2: sum the 4 token probabilities of each block. Masked entries have
    # s = -1e10 so exp(s - m) underflows to 0; blocks past nblim store zeros.
    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    for start in range(0, NB, BC):
        nb = start + tl.arange(0, BC)
        p_ptr = P + ((b * HQ + hq) * T + offs_m[:, None]) * NB + nb[None, :]
        p_mask = (offs_m[:, None] < T) & (nb[None, :] < NB)
        if start < nblim:
            s0, s1, s2, s3 = _teacher_tile_scores(q, k_base, offs_m, nb, offs_d, T, D, SCALE)
            psum = (tl.exp(s0 - m_i[:, None]) + tl.exp(s1 - m_i[:, None])
                    + tl.exp(s2 - m_i[:, None]) + tl.exp(s3 - m_i[:, None])) / l_safe[:, None]
            tl.store(p_ptr, psum, mask=p_mask)
        else:
            tl.store(p_ptr, tl.zeros((BM, BC), tl.float32), mask=p_mask)


def teacher_block_probs_t(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """q [B,HQ,T,DH], k [B,HKV,T,DH] -> P_blk [B,HKV,T,ceil(T/4)] fp32."""
    b, hq, t, dh = q.shape
    hkv = k.shape[1]
    nb = (t + 3) // 4
    p_head = torch.empty((b, hq, t, nb), device=q.device, dtype=torch.float32)
    bd = triton.next_power_of_2(dh)
    # BM=64 / BC=32 / 4 warps: tuned at the 2-token layout; block count halved
    # but each block loads 4 token keys, so the total token work is unchanged.
    BM, BC = 64, 32
    _teacher_pblk_kernel[(triton.cdiv(t, BM), b * hq)](
        q, k, p_head,
        t, nb, 1.0 / math.sqrt(dh),
        HQ=hq, HKV=hkv, HG=hq // hkv, D=dh, BM=BM, BC=BC, BD=bd,
        num_warps=4,
    )
    return p_head.view(b, hkv, hq // hkv, t, nb).mean(dim=2)
