"""Dense-teacher -> sparse-retriever distillation with strictly causal block keys.

Architecture (per layer):
  dense teacher : 8 Q heads / 2 KV heads (GQA 4:1),  d_head = hidden/8 = 96
  retriever     : 4 Q heads / 1 KV head  (GQA 4:1),  same d_head, own Wq_r/Wk_r

The teacher is the dense attention score S = Q K^T / sqrt(d_head) of the current
layer (detached). Softmax -> sum over each 2-token block -> average the 4 Q heads
belonging to each KV group gives P_blk [B, 2, T, T/2], a causal block-level
probability distribution. The student retriever produces R_grp of the same shape
and is trained with cross-entropy; top-k is used only at inference/Stage C, so no
differentiable top-k is needed during distillation.

Strict causality matters here: a naive K_hat[b] = mean(K[2b], K[2b+1]) would let
position i=2b read K[2b+1] through the diagonal block, leaking the next token.
Instead we keep two causal block keys:
  K0[b] = K[2b]                       (only first token of block visible)
  K1[b] = mean(K[2b], K[2b+1])        (both tokens visible, after RoPE)
and pick K0 for the diagonal block at even i, K1 everywhere else. Teacher P_blk
automatically agrees because its token-level causal mask zeroes j=2b+1 at i=2b.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import teacher_triton as _tt
except ImportError:
    from . import teacher_triton as _tt

try:
    import sparse_attn_triton as _bsa
except ImportError:
    from . import sparse_attn_triton as _bsa

try:
    import retriever_triton as _rt
except ImportError:
    from . import retriever_triton as _rt

# model.py imports this module, so resolve apply_rope lazily to avoid a cycle.
_apply_rope = None


def _rope(x, cos, sin):
    global _apply_rope
    if _apply_rope is None:
        try:
            from core_forward import apply_rope
        except ImportError:
            from .model import apply_rope
        _apply_rope = apply_rope
    return _apply_rope(x, cos, sin)


NEG_INF_FP16_SAFE = -1e4  # finite so 0 * log_prob never becomes NaN under GradScaler

BLK = 4  # tokens per key block (Qwen-style 4-token blocks; was 2)


def block_counts(t: int) -> int:
    return (t + BLK - 1) // BLK


def causal_block_mask(t: int, device):
    """[1, 1, T, T/4]: block b starts at 4b, so legal iff 4b <= i."""
    pos = torch.arange(t, device=device)
    starts = torch.arange(block_counts(t), device=device) * BLK
    return starts[None, None, None, :] > pos[None, None, :, None]


def dense_teacher_block_probs(q: torch.Tensor, k: torch.Tensor):
    """q [B,HQ,T,DH], k [B,HKV,T,DH] -> P_blk [B,HKV,T,T/2] in fp32.

    Aggregates dense softmax probability mass per 2-token block, then averages
    the HQ/HKV query heads inside each KV group. Detached: teacher is frozen.
    """
    b, hq, t, dh = q.shape
    hkv = k.shape[1]
    assert hq % hkv == 0
    # Fused Triton path avoids materializing the fp32 [B,HQ,T,T] score matrix
    # (168 MB at production shape) and the repeat_interleave K copy. Verified
    # numerically identical to this reference to 1.2e-7 (scripts/_verify_teacher_triton.py).
    if q.is_cuda and q.dtype == torch.float16 and _tt.HAS_TRITON:
        return _tt.teacher_block_probs_t(q, k)
    k_rep = k.repeat_interleave(hq // hkv, dim=1)
    scale = 1.0 / math.sqrt(dh)
    s = torch.matmul(q.detach().float(), k_rep.detach().float().transpose(-2, -1)) * scale
    pos = torch.arange(t, device=q.device)
    s = s.masked_fill(pos[None, None, :, None] < pos[None, None, None, :], float("-inf"))
    p = F.softmax(s, dim=-1)
    pad = (-t) % BLK
    if pad:
        p = F.pad(p, (0, pad))  # pad zero key columns; nb = ceil(T/4)
    nb = block_counts(t)
    p = p.view(b, hq, t, nb, BLK).sum(dim=-1)               # [B,HQ,T,nb]
    p = p.view(b, hkv, hq // hkv, t, nb).mean(dim=2)        # [B,HKV,T,nb]
    p = p.masked_fill(causal_block_mask(t, q.device), 0.0)
    return p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)


class StrictBlockRetriever(nn.Module):
    """4Q/1KV retriever producing strictly causal block logits [B,2,T,T/2]."""

    def __init__(self, d: int, d_head: int, q_heads: int = 4, kv_heads: int = 1,
                 groups: int = 2):
        super().__init__()
        assert q_heads % groups == 0 and kv_heads == 1
        self.d_head = d_head
        self.q_heads = q_heads
        self.groups = groups
        self.scale = 1.0 / math.sqrt(d_head)
        # Own projections: the retriever scores compressed block keys, a different
        # space from the dense token-level Q/K, so sharing Wq/Wk would couple them.
        self.wq_r = nn.Linear(d, q_heads * d_head, bias=False)
        self.wk_r = nn.Linear(d, kv_heads * d_head, bias=False)

    def _rope_qk(self, z, cos, sin):
        """Project z to 4Q/1KV q/k and apply RoPE. Shared by forward/distill:
        RoPE at the original token positions BEFORE averaging into block keys
        (RoPE(2b) != RoPE(2b+1), averaging first would rotate the wrong angles)."""
        b, t, d = z.shape
        dh, hq = self.d_head, self.q_heads
        q = F.linear(z, self.wq_r.weight).view(b, t, hq, dh).permute(0, 2, 1, 3)
        k = F.linear(z, self.wk_r.weight).view(b, t, 1, dh).permute(0, 2, 1, 3)
        return _rope(q, cos, sin), _rope(k, cos, sin)

    def forward(self, z: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """z [B,T,D] (already RMS-normalized) -> R_grp [B,groups,T,T/4], fp32.

        Lightning-indexer style score: sum over the group's Q heads of
        ReLU(q_h . k_block) with cumulative causal block keys (k_j averages the
        first j+1 tokens of the 4-token block; query i uses j = min(i-4b, 3)).
        """
        b, t, d = z.shape
        dh, hq = self.d_head, self.q_heads
        nb = block_counts(t)
        q, k = self._rope_qk(z, cos, sin)
        pad = (-t) % BLK
        kp = F.pad(k, (0, 0, 0, pad)) if pad else k
        kb = kp.float().view(b, 1, nb, BLK, dh)
        denom = torch.arange(1, BLK + 1, device=z.device, dtype=torch.float32)
        cum = kb.cumsum(dim=3) / denom.view(1, 1, 1, BLK, 1)   # [B,1,nb,BLK,DH]
        qg = q.float().view(b, self.groups, hq // self.groups, t, dh)
        s = F.relu(torch.einsum("bghid,bpnjd->bghijn", qg, cum))
        use = (torch.arange(t, device=z.device)[:, None]
               - BLK * torch.arange(nb, device=z.device)[None, :]).clamp(0, BLK - 1)
        r = torch.zeros((b, self.groups, hq // self.groups, t, nb), device=z.device)
        for j in range(BLK):
            r = torch.where((use == j)[None, None, None], s[..., j, :], r)
        r = r.sum(dim=2) * self.scale
        r = r.masked_fill(causal_block_mask(t, z.device), NEG_INF_FP16_SAFE)
        return r

    def distill(self, z, cos, sin, p_blk, topk=None):
        """Fused scoring + distillation CE (Triton): returns (ce, recall, idx).

        The student's update is only the cross-entropy of its own block logits
        against the teacher's P_blk, so ce (and its gradient back to wq_r/wk_r
        through q/k) is all that is required. topk/recall are computed only
        when the caller asks for the selected block index (stage C sparse
        attention needs it); stage B passes topk=None and skips both the
        binary-search top-k kernel and the recall gather.
        """
        q, k = self._rope_qk(z, cos, sin)
        ce, r_grp, _ = _rt.retriever_distill_t(q, k, p_blk, self.scale)
        if topk is None:
            return ce, None, None
        with torch.no_grad():
            kk = min(topk, r_grp.shape[-1])
            # 0.10 ms vs 1.2 ms for torch.topk on [5,2,1024,512]; order is
            # undefined but callers only scatter/gather with the index set.
            idx = _rt.topk_idx_t(r_grp, kk)
            recall = p_blk.gather(-1, idx).sum(dim=-1).mean()
        return ce, recall.detach(), idx


def distill_metrics(p_blk: torch.Tensor, r_grp: torch.Tensor, topk=None):
    """Cross-entropy (and, when topk is given, recall@topk) for the fp32 path."""
    nb = p_blk.shape[-1]
    log_p = F.log_softmax(r_grp, dim=-1)
    ce = -(p_blk * log_p).sum(dim=-1).mean()
    if topk is None:
        return ce, None, None
    with torch.no_grad():
        k = min(topk, nb)
        idx = _rt.topk_idx_t(r_grp, k)
        recall = p_blk.gather(-1, idx).sum(dim=-1).mean()
    return ce, recall.detach(), idx


def sparse_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     block_idx: torch.Tensor) -> torch.Tensor:
    """Exact block-sparse attention via explicit token mask over original K/V.

    q [B,HQ,T,DH], k/v [B,HKV,T,DH], block_idx [B,HKV,T,k_blocks] -> [B,T,HQ,DH].

    Per-query K/V gather produced 5D tensors (~6k tok/s); union-gather with
    torch.unique added 120 host syncs per batch (~13k tok/s). Masking the full
    K/V instead is mathematically identical (unselected tokens get -inf in the
    softmax), has zero host syncs, and runs ~2x faster. Keep autograd enabled
    so LM loss still trains Wq/Wk/Wv through q/k/v; block_idx is an integer
    top-k selection and carries no gradient into the retriever (that path is
    trained by the distillation CE only).
    """
    b, hq, t, dh = q.shape
    hkv = k.shape[1]
    assert hq % hkv == 0
    hg = hq // hkv
    nb = block_counts(t)
    k_blk = min(block_idx.shape[-1], nb)
    block_idx = block_idx[:, :, :, :k_blk]
    sel = torch.zeros((b, hkv, t, nb), device=q.device, dtype=torch.bool)
    sel.scatter_(3, block_idx, True)
    # Block 0 starts at position 0 and is legal for every query. Forcing it in
    # guarantees no row is fully masked (NaN at small i when topk << nb).
    sel[..., 0] = True
    if q.is_cuda and q.dtype == torch.float16 and _bsa.HAS_TRITON:
        return _bsa.block_sparse_attention_t(q, k, v, sel)
    pos_q = torch.arange(t, device=q.device)
    pos_k = torch.arange(BLK * nb, device=q.device)
    tok_mask = sel.repeat_interleave(BLK, dim=-1) & (pos_k[None, None, None, :] <= pos_q[None, None, :, None])
    pad = BLK * nb - t
    kt = k if pad == 0 else F.pad(k, (0, 0, 0, pad))
    vt = v if pad == 0 else F.pad(v, (0, 0, 0, pad))
    scale = 1.0 / math.sqrt(dh)
    out = torch.empty((b, hq, t, dh), device=q.device, dtype=q.dtype)
    for bi in range(b):
        for g in range(hkv):
            q_c = q[bi, g * hg:(g + 1) * hg, :, :].unsqueeze(1)  # [hg,1,T,DH]
            k_c = kt[bi, g:g + 1].expand(hg, -1, -1, -1)         # [hg,1,2*nb,DH]
            v_c = vt[bi, g:g + 1].expand(hg, -1, -1, -1)
            mask4 = tok_mask[bi, g].unsqueeze(0).unsqueeze(1)    # [1,1,T,2*nb]
            out[bi, g * hg:(g + 1) * hg] = F.scaled_dot_product_attention(
                q_c, k_c, v_c, attn_mask=mask4, scale=scale).squeeze(1)
    return out.permute(0, 2, 1, 3)  # [B,T,HQ,DH]
