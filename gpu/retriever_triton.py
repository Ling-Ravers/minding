"""Triton fused retriever scoring + distillation CE (4-token blocks, ReLU).

Lightning-indexer style score: each group sums ReLU(q_h . k_block) over its
Q heads instead of averaging logits, and block keys are cumulative causal
averages of 4-token blocks (k_j = mean of the first j+1 tokens, query i uses
j = min(i - 4b, 3)). Replaces the fp32 score tensors and the separate
log_softmax/CE pass with:
  fwd: one kernel computing R_grp [B,2,T,NB], per-row lse and CE directly
       from RoPE'd q/k and the dense teacher P_blk.
  bwd: dR = (softmax(R_grp) - P_blk) / (B*G*T) * grad_ce, scattered back to
       q and to the four cumulative block keys (the ReLU mask is recomputed
       from q.k), then merged into dk: K[4b] gets dk0 + 0.5*dk1 + dk2/3 +
       dk3/4, K[4b+1] gets 0.5*dk1 + dk2/3 + dk3/4, and so on.
"""

import torch
import triton
import triton.language as tl

HAS_TRITON = True
BLK = 4


@triton.jit
def _ret_load_k4(k_base, j0, j1, j2, j3, rd, dmask, D, T):
    """Four cumulative causal block keys (fp16): k0=K[4b], k1=avg(first 2),
    k2=avg(first 3), k3=avg(all 4). Requires T % 4 == 0 (tail keys padded with 0)."""
    a = tl.load(k_base + j0[:, None] * D + rd[None, :], mask=(j0[:, None] < T) & dmask, other=0.0)
    b = tl.load(k_base + j1[:, None] * D + rd[None, :], mask=(j1[:, None] < T) & dmask, other=0.0)
    c = tl.load(k_base + j2[:, None] * D + rd[None, :], mask=(j2[:, None] < T) & dmask, other=0.0)
    d = tl.load(k_base + j3[:, None] * D + rd[None, :], mask=(j3[:, None] < T) & dmask, other=0.0)
    af = a.to(tl.float32)
    bf = b.to(tl.float32)
    cf = c.to(tl.float32)
    df = d.to(tl.float32)
    return (a,
            (0.5 * (af + bf)).to(tl.float16),
            ((af + bf + cf) * (1.0 / 3.0)).to(tl.float16),
            (0.25 * (af + bf + cf + df)).to(tl.float16))


@triton.jit
def _ret_use(offs_m, nb):
    """Cumulative-key index j = min(i - 4b, 3); invalid blocks clamp to 0 and
    are masked out by the callers' valid mask."""
    rel = offs_m[:, None] - 4 * nb[None, :]
    return tl.minimum(tl.maximum(rel, 0), 3)


@triton.jit
def _ret_fwd(Q, K, P, R, LSE, CE,
             T, NB, SCALE,
             HQ: tl.constexpr, HG: tl.constexpr, G: tl.constexpr,
             D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G
    g = pid_bg % G
    offs_m = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, BD)
    dmask = rd[None, :] < D
    mmask = offs_m[:, None] < T
    q_base = Q + (b * HQ + g * HG) * T * D
    k_base = K + b * T * D
    r_base = R + (b * G + g) * T * NB
    p_base = P + (b * G + g) * T * NB

    m_i = tl.full((BM,), -1e10, tl.float32)
    s_i = tl.zeros((BM,), tl.float32)
    pr = tl.zeros((BM,), tl.float32)

    for nb0 in range(0, NB, BC):
        nb = nb0 + tl.arange(0, BC)
        j0 = 4 * nb
        ka, kb, kc, kd = _ret_load_k4(k_base, j0, j0 + 1, j0 + 2, j0 + 3, rd, dmask, D, T)
        r0 = tl.zeros((BM, BC), tl.float32)
        r1 = tl.zeros((BM, BC), tl.float32)
        r2 = tl.zeros((BM, BC), tl.float32)
        r3 = tl.zeros((BM, BC), tl.float32)
        for h in tl.static_range(HG):
            qh = tl.load(q_base + (h * T + offs_m[:, None]) * D + rd[None, :],
                         mask=mmask & dmask, other=0.0)
            r0 += tl.maximum(tl.dot(qh, tl.trans(ka)), 0.0)
            r1 += tl.maximum(tl.dot(qh, tl.trans(kb)), 0.0)
            r2 += tl.maximum(tl.dot(qh, tl.trans(kc)), 0.0)
            r3 += tl.maximum(tl.dot(qh, tl.trans(kd)), 0.0)
        use = _ret_use(offs_m, nb)
        r = tl.where(use == 0, r0, tl.where(use == 1, r1, tl.where(use == 2, r2, r3))) * SCALE
        valid = (4 * nb[None, :] <= offs_m[:, None]) & (nb[None, :] < NB)
        r = tl.where(valid, r, -1e4)
        msk = mmask & (nb[None, :] < NB)
        tl.store(r_base + offs_m[:, None] * NB + nb[None, :], r, mask=msk)
        m_new = tl.maximum(m_i, tl.max(r, 1))
        alpha = tl.exp(m_i - m_new)
        s_i = s_i * alpha + tl.sum(tl.exp(r - m_new[:, None]), 1)
        m_i = m_new
        pv = tl.load(p_base + offs_m[:, None] * NB + nb[None, :], mask=msk, other=0.0)
        pr += tl.sum(pv * r, 1)

    s_safe = tl.where(s_i > 0.0, s_i, 1.0)
    lse = m_i + tl.log(s_safe)
    ce_row = lse - pr
    tl.store(LSE + (b * G + g) * T + offs_m, lse, mask=offs_m < T)
    tl.store(CE + (b * G + g) * T + offs_m, ce_row, mask=offs_m < T)


@triton.jit
def _ret_dr_row(r_base, p_base, lse, offs_m, nb, T, NB, SCALE, gsc, msk_row):
    """dR = (softmax(R) - P_blk) * gsc masked to the causal valid region.

    dR is ~1e-6..1e-4 (CE is averaged over B*G*T); casting ds to fp16
    underflows to subnormals and loses ~50% of the gradient, so the backward
    dots stay fp32 (TF32 / ieee) with fp16 inputs upcast.
    """
    msk = msk_row & (nb[None, :] < NB)
    r = tl.load(r_base + offs_m[:, None] * NB + nb[None, :], mask=msk, other=0.0)
    pv = tl.load(p_base + offs_m[:, None] * NB + nb[None, :], mask=msk, other=0.0)
    dR = (tl.exp(r - lse[:, None]) - pv) * gsc
    valid = (4 * nb[None, :] <= offs_m[:, None]) & (nb[None, :] < NB)
    return tl.where(valid, dR, 0.0)


@triton.jit
def _ret_bwd_dq(Q, K, P, R, LSE, GSCAL, DQ,
                T, NB, SCALE,
                HQ: tl.constexpr, HG: tl.constexpr, G: tl.constexpr,
                D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G
    g = pid_bg % G
    offs_m = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, BD)
    dmask = rd[None, :] < D
    mmask = offs_m[:, None] < T
    lse = tl.load(LSE + (b * G + g) * T + offs_m, mask=offs_m < T, other=0.0)
    gsc = tl.load(GSCAL)
    k_base = K + b * T * D
    r_base = R + (b * G + g) * T * NB
    p_base = P + (b * G + g) * T * NB

    for h in tl.static_range(HG):
        qh = tl.load(Q + ((b * HQ + g * HG + h) * T + offs_m[:, None]) * D + rd[None, :],
                     mask=mmask & dmask, other=0.0)
        dq = tl.zeros((BM, BD), tl.float32)
        for nb0 in range(0, NB, BC):
            nb = nb0 + tl.arange(0, BC)
            j0 = 4 * nb
            ka, kb, kc, kd = _ret_load_k4(k_base, j0, j0 + 1, j0 + 2, j0 + 3, rd, dmask, D, T)
            dR = _ret_dr_row(r_base, p_base, lse, offs_m, nb, T, NB, SCALE, gsc, mmask)
            use = _ret_use(offs_m, nb)
            gr = dR * SCALE
            s0 = tl.dot(qh, tl.trans(ka))
            s1 = tl.dot(qh, tl.trans(kb))
            s2 = tl.dot(qh, tl.trans(kc))
            s3 = tl.dot(qh, tl.trans(kd))
            m0 = tl.where((use == 0) & (s0 > 0.0), gr, 0.0)
            m1 = tl.where((use == 1) & (s1 > 0.0), gr, 0.0)
            m2 = tl.where((use == 2) & (s2 > 0.0), gr, 0.0)
            m3 = tl.where((use == 3) & (s3 > 0.0), gr, 0.0)
            dq += (tl.dot(m0, ka.to(tl.float32)) + tl.dot(m1, kb.to(tl.float32))
                   + tl.dot(m2, kc.to(tl.float32)) + tl.dot(m3, kd.to(tl.float32)))
        tl.store(DQ + ((b * HQ + g * HG + h) * T + offs_m[:, None]) * D + rd[None, :],
                 dq.to(tl.float16), mask=mmask & dmask)


@triton.jit
def _ret_bwd_dk(Q, K, P, R, LSE, GSCAL, DK_PART,
                T, NB, SCALE, NBATCH,
                HQ: tl.constexpr, HG: tl.constexpr, G: tl.constexpr,
                D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    """dk from dR: per block, sum over query rows of the ReLU-masked outer q.

    Each Q head has its own ReLU mask (s_j = q_h . k_j > 0), so the mask is
    recomputed here from Q and the block keys. ds stays fp32 and the dots use
    ieee fp32 (values ~1e-5 would underflow fp16). Both query groups share the
    single KV head, so each group writes its own [G, B, T, D] slice.
    """
    pid_k = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G
    g = pid_bg % G
    nb = pid_k * BC + tl.arange(0, BC)
    rd = tl.arange(0, BD)
    dmask = rd[None, :] < D
    kbase = nb < NB
    r_base = R + (b * G + g) * T * NB
    p_base = P + (b * G + g) * T * NB
    lse_base = LSE + (b * G + g) * T
    q_base = Q + (b * HQ + g * HG) * T * D
    k_base = K + b * T * D
    gsc = tl.load(GSCAL)
    j0 = 4 * nb
    ka, kb, kc, kd = _ret_load_k4(k_base, j0, j0 + 1, j0 + 2, j0 + 3, rd, dmask, D, T)
    dk0 = tl.zeros((BC, BD), tl.float32)
    dk1 = tl.zeros((BC, BD), tl.float32)
    dk2 = tl.zeros((BC, BD), tl.float32)
    dk3 = tl.zeros((BC, BD), tl.float32)

    for m0 in range(0, T, BM):
        offs_m = m0 + tl.arange(0, BM)
        mmask = offs_m < T
        mmask2 = mmask[:, None]
        lse = tl.load(lse_base + offs_m, mask=mmask, other=0.0)
        dR = _ret_dr_row(r_base, p_base, lse, offs_m, nb, T, NB, SCALE, gsc,
                         mmask2 & kbase[None, :])
        use = _ret_use(offs_m, nb)
        gr = dR * SCALE
        for h in tl.static_range(HG):
            qh = tl.load(q_base + (h * T + offs_m[:, None]) * D + rd[None, :],
                         mask=mmask2 & dmask, other=0.0)
            s0 = tl.dot(qh, tl.trans(ka))
            s1 = tl.dot(qh, tl.trans(kb))
            s2 = tl.dot(qh, tl.trans(kc))
            s3 = tl.dot(qh, tl.trans(kd))
            m0_ = tl.where((use == 0) & (s0 > 0.0), gr, 0.0)
            m1_ = tl.where((use == 1) & (s1 > 0.0), gr, 0.0)
            m2_ = tl.where((use == 2) & (s2 > 0.0), gr, 0.0)
            m3_ = tl.where((use == 3) & (s3 > 0.0), gr, 0.0)
            qf = qh.to(tl.float32)
            dk0 += tl.dot(tl.trans(m0_), qf, input_precision="ieee")
            dk1 += tl.dot(tl.trans(m1_), qf, input_precision="ieee")
            dk2 += tl.dot(tl.trans(m2_), qf, input_precision="ieee")
            dk3 += tl.dot(tl.trans(m3_), qf, input_precision="ieee")

    base = (g * NBATCH + b) * T
    c = 1.0 / 3.0
    tl.store(DK_PART + (base + (j0 + 0)[:, None]) * D + rd[None, :],
             dk0 + 0.5 * dk1 + c * dk2 + 0.25 * dk3,
             mask=kbase[:, None] & ((j0 + 0)[:, None] < T) & dmask)
    tl.store(DK_PART + (base + (j0 + 1)[:, None]) * D + rd[None, :],
             0.5 * dk1 + c * dk2 + 0.25 * dk3,
             mask=kbase[:, None] & ((j0 + 1)[:, None] < T) & dmask)
    tl.store(DK_PART + (base + (j0 + 2)[:, None]) * D + rd[None, :],
             c * dk2 + 0.25 * dk3,
             mask=kbase[:, None] & ((j0 + 2)[:, None] < T) & dmask)
    tl.store(DK_PART + (base + (j0 + 3)[:, None]) * D + rd[None, :],
             0.25 * dk3,
             mask=kbase[:, None] & ((j0 + 3)[:, None] < T) & dmask)


@triton.jit
def _topk_idx_kernel(R, IDX, NB, K, BN: tl.constexpr):
    """Per-row top-K indices of [rows, NB] fp32, unsorted.

    torch.topk on [5,2,T,NB] costs ~1.2 ms/layer; binary search on the
    order-preserving uint32 key of the fp32 bits needs 32 reductions and then
    one cumsum compaction: 0.10 ms/layer, identical selected set.
    Callers only need the set (scatter into sel / gather p_blk), not ordering.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BN)
    valid = offs < NB
    x = tl.load(R + row * NB + offs, mask=valid, other=0.0)
    b = x.to(tl.uint32, bitcast=True)
    key = tl.where((b >> 31) != 0, ~b, b | 0x80000000)
    key = tl.where(valid, key, 0)
    lo = tl.zeros((), tl.uint32)
    hi = tl.full((), 0xFFFFFFFF, tl.uint32)
    for _ in tl.static_range(32):
        mid = lo + ((hi - lo) >> 1) + 1
        take = tl.sum((key >= mid).to(tl.int32), axis=0) >= K
        lo = tl.where(take, mid, lo)
        hi = tl.where(take, hi, mid - 1)
    sel = (key >= lo) & valid
    pos = tl.cumsum(sel.to(tl.int32), axis=0) - 1
    tl.store(IDX + row * K + pos, offs.to(tl.int64), mask=sel & (pos < K))


def topk_idx_t(x: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest values along the last dim (order undefined)."""
    nb = x.shape[-1]
    k = min(int(k), nb)
    if not (x.is_cuda and x.dtype == torch.float32 and x.is_contiguous() and HAS_TRITON):
        return x.topk(k, dim=-1).indices
    rows = x.numel() // nb
    idx = torch.empty((rows, k), device=x.device, dtype=torch.int64)
    _topk_idx_kernel[(rows,)](x, idx, nb, k, BN=triton.next_power_of_2(nb),
                              num_warps=1)
    return idx.view(*x.shape[:-1], k)


class _RetDistillFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, p_blk, scale):
        # q [B,HQ,T,DH] fp16, k [B,1,T,DH] fp16, p_blk [B,G,T,NB] fp32
        b, hq, t, dh = q.shape
        g = p_blk.shape[1]
        nb = p_blk.shape[-1]
        r_grp = torch.empty((b, g, t, nb), device=q.device, dtype=torch.float32)
        lse = torch.empty((b, g, t), device=q.device, dtype=torch.float32)
        ce_rows = torch.empty((b, g, t), device=q.device, dtype=torch.float32)
        bd = triton.next_power_of_2(dh)
        BM, BC = 16, 32
        grid = (triton.cdiv(t, BM), b * g)
        _ret_fwd[grid](q, k, p_blk, r_grp, lse, ce_rows,
                       t, nb, scale,
                       HQ=hq, HG=hq // g, G=g, D=dh, BD=bd, BM=BM, BC=BC,
                       num_warps=4)
        ce = ce_rows.mean()
        ctx.mark_non_differentiable(r_grp, lse)
        ctx.save_for_backward(q, k, p_blk, r_grp, lse)
        ctx.scale = scale
        return ce, r_grp, lse

    @staticmethod
    def backward(ctx, d_ce, d_r, d_lse):
        q, k, p_blk, r_grp, lse = ctx.saved_tensors
        b, hq, t, dh = q.shape
        g = p_blk.shape[1]
        nb = p_blk.shape[-1]
        hg = hq // g
        gsc = d_ce.to(torch.float32) / (b * g * t)
        dq = torch.empty_like(q)
        bd = triton.next_power_of_2(dh)
        BM, BC = 16, 32
        _ret_bwd_dq[(triton.cdiv(t, BM), b * g)](
            q, k, p_blk, r_grp, lse, gsc, dq,
            t, nb, ctx.scale,
            HQ=hq, HG=hg, G=g, D=dh, BD=bd, BM=BM, BC=BC, num_warps=4)
        dk_part = torch.empty((g, b, t, dh), device=q.device, dtype=torch.float32)
        _ret_bwd_dk[(triton.cdiv(nb, BC), b * g)](
            q, k, p_blk, r_grp, lse, gsc, dk_part,
            t, nb, ctx.scale, b,
            HQ=hq, HG=hg, G=g, D=dh, BD=bd, BM=BM, BC=BC, num_warps=4)
        dk = dk_part.sum(0).to(k.dtype).unsqueeze(1)
        return dq, dk, None, None


def retriever_distill_t(q, k, p_blk, scale):
    """Returns (ce, r_grp, lse); only ce is differentiable (to q, k)."""
    return _RetDistillFn.apply(q, k, p_blk, float(scale))
