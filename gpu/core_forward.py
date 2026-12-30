"""PyTorch GPU model with two architecture presets: tradition and mix.

Shared ops:
  - RMSNormMul : r = sqrt(mean(x^2) + 1e-4), out = x/r * gamma (gamma starts at 1)
  - RoPE       : adjacent pairs (2i, 2i+1), theta_i = 10000^(-2i/d_head), base 10000
  - LM head    : tied with tok_emb  (logits = x @ emb^T)
  - Weight init: uniform(-0.1, 0.1) (matches the CPU baseline init range), gamma = 1.0

tradition: all layers dense GQA (8Q/2KV) + SwiGLU FFN.
mix      : groups of (2x sparse-retriever + 1x full dense GQA) + PCZ-FFN.
"""
import math
from typing import TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton_ops as _top
except ImportError:
    from . import triton_ops as _top

try:
    import sparse_retriever as _sr
except ImportError:
    from . import sparse_retriever as _sr

try:
    import fused_ce as _fce
except ImportError:
    from . import fused_ce as _fce

try:
    import swiglu_triton as _swi
except ImportError:
    from . import swiglu_triton as _swi

RMS_EPS = 1e-4
ROPE_BASE = 10000.0
USE_TRITON = _top.HAS_TRITON

# The only two architectures on this branch. All model dimensions are fixed by
# the preset so `--arch` is the single architecture switch in training.
class ArchPreset(TypedDict):
    blocks: int
    d: int
    heads: int
    kv_heads: int
    dff: int
    ffn_op: str
    full_every: int


ARCH_PRESETS: dict[str, ArchPreset] = {
    "tradition": {"blocks": 12, "d": 768, "heads": 8, "kv_heads": 2,
                  "dff": 2048, "ffn_op": "swiglu", "full_every": 0},
    "mix": {"blocks": 15, "d": 768, "heads": 8, "kv_heads": 2,
            "dff": 2048, "ffn_op": "pcz", "full_every": 3},
}


def set_triton(enabled: bool):
    global USE_TRITON
    USE_TRITON = bool(enabled) and _top.HAS_TRITON


def rms_norm_mul(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    # Fused Triton path only for the real fp16 model shape (D<=1024); all other
    # cases (CPU, fp32) keep the exact PyTorch implementation.
    if USE_TRITON and x.is_cuda and x.dtype == torch.float16 and x.shape[-1] <= 1024:
        return _top.rms_norm_mul_t(x, gamma, RMS_EPS)
    dtype = x.dtype
    xf = x.float()
    r = torch.sqrt(xf.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    y = (xf / r) * gamma.float()
    return y.to(dtype)


def build_rope(max_seq: int, d_head: int, device=None, dtype=torch.float32):
    """Precompute [T, D_h/2] cos/sin once; replaces 24x per-layer recompute.
    Keeps fp32 angular precision, cast to activation dtype at use site."""
    if device is None:
        device = torch.device("cpu")
    half = d_head // 2
    inv = torch.pow(
        torch.tensor(ROPE_BASE, device=device, dtype=torch.float32),
        -(torch.arange(half, device=device, dtype=torch.float32) * 2.0) / d_head,
    )
    ang = torch.arange(max_seq, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().to(dtype).contiguous(), ang.sin().to(dtype).contiguous()


def apply_rope(x: torch.Tensor, cos: torch.Tensor | None = None,
               sin: torch.Tensor | None = None) -> torch.Tensor:
    """x: [B, H, T, D_h]. Adjacent-pair rotation matching core.rs::rope."""
    _, _, t, d = x.shape
    if cos is None or sin is None:
        cos, sin = build_rope(t, d, x.device)
    c = cos[None, None, :t, :].to(x.dtype)
    s = sin[None, None, :t, :].to(x.dtype)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out0 = x0 * c - x1 * s
    out1 = x0 * s + x1 * c
    out = torch.stack((out0, out1), dim=-1).flatten(-2)
    return out


class Attention(nn.Module):
    """Full dense GQA (8Q/2KV), optionally paired with a 4Q/1KV block retriever.

    LoPS-64 linear attention was removed: the paired ablations showed the scalar
    decay / additive state loses to full attention at this scale, so mix now uses
    2 sparse-retriever layers + 1 full dense GQA layer per 3-layer group.
    Rejected alternatives were not kept in the production path: per-head output
    gate on the attention residual (strict paired ablation +0.6887 loss); CUDA
    Graph and chunked CE measured -10% / +11% cost and --ce-chunk is dropped.

    Returns (out, distill_loss, metrics). distill_loss is a separate loss graph
    for the retriever; stage="dense" keeps it at zero.
    """

    def __init__(self, d: int, h: int, kv_h: int | None = None,
                 use_retriever: bool = True, ret_q_heads: int = 4):
        super().__init__()
        assert d % h == 0
        self.h = h
        self.kv_h = h if kv_h is None else kv_h
        assert h % self.kv_h == 0
        self.d_head = d // h
        self.wq = nn.Linear(d, h * self.d_head, bias=False)
        self.wk = nn.Linear(d, self.kv_h * self.d_head, bias=False)
        self.wv = nn.Linear(d, self.kv_h * self.d_head, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.gamma_attn = nn.Parameter(torch.ones(d))
        self.retriever = (_sr.StrictBlockRetriever(d, self.d_head, ret_q_heads, 1, self.kv_h)
                          if use_retriever else None)

    def _qkv_rope(self, z, cos, sin, b, t):
        """Packed Q|K|V GEMM + RoPE on Q/K. One fused GEMM keeps all weight
        grads connected and every pre-existing state_dict key intact."""
        hq, hkv, dh = self.h, self.kv_h, self.d_head
        q_len, kv_len = hq * dh, hkv * dh
        w = torch.cat((self.wq.weight, self.wk.weight, self.wv.weight), dim=0)
        qkv = F.linear(z, w)
        if USE_TRITON and cos is not None and qkv.is_cuda and qkv.dtype == torch.float16:
            q, k = _top.rope_qk_t(qkv, cos, sin, hq, hkv)
            v = qkv[:, :, q_len + kv_len:].view(b, t, hkv, dh).permute(0, 2, 1, 3)
        else:
            q = apply_rope(qkv[:, :, :q_len].view(b, t, hq, dh).permute(0, 2, 1, 3), cos, sin)
            k = apply_rope(qkv[:, :, q_len:q_len + kv_len].view(b, t, hkv, dh).permute(0, 2, 1, 3), cos, sin)
            v = qkv[:, :, q_len + kv_len:].view(b, t, hkv, dh).permute(0, 2, 1, 3)
        return q, k, v

    def _distill(self, z, q, k, cos, sin, topk, need_idx):
        """Dense-teacher block probabilities -> retriever CE (separate graph).
        z is detached so CE updates ONLY Wq_r/Wk_r and never leaks into the
        trunk or earlier layers. The top-k search and recall metric are only
        computed when the sparse forward needs the block index (stage C)."""
        p_blk = _sr.dense_teacher_block_probs(q, k)
        k_top = topk if need_idx else None
        if USE_TRITON and q.is_cuda and q.dtype == torch.float16:
            ce, recall, block_idx = self.retriever.distill(
                z.detach(), cos, sin, p_blk, k_top)
        else:
            r_grp = self.retriever(z.detach(), cos, sin)
            ce, recall, block_idx = _sr.distill_metrics(p_blk, r_grp, k_top)
        return ce, recall, block_idx

    def forward(self, x: torch.Tensor, cos: torch.Tensor | None = None,
                sin: torch.Tensor | None = None,
                residual: torch.Tensor | None = None,
                stage: str = "dense", topk: int = 128):
        b, t, d = x.shape
        z = rms_norm_mul(x, self.gamma_attn)
        hq, hkv, dh = self.h, self.kv_h, self.d_head
        q, k, v = self._qkv_rope(z, cos, sin, b, t)
        dloss = z.new_zeros(())
        metrics = None
        block_idx = None
        if stage != "dense" and self.retriever is not None:
            ce, recall, block_idx = self._distill(z, q, k, cos, sin, topk,
                                                  need_idx=(stage == "sparse"))
            dloss = ce
            metrics = {"recall": recall} if recall is not None else None
        if stage == "sparse" and self.retriever is not None:
            ctx = _sr.sparse_attention(q, k, v, block_idx)  # [B,T,HQ,DH]
        else:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                 enable_gqa=(hkv != hq),
                                                 scale=1.0 / math.sqrt(dh))
            ctx = ctx.permute(0, 2, 1, 3)  # [B, T, H, D_h]
        ctx = ctx.reshape(b, t, d)
        if residual is not None:
            return torch.addmm(residual.reshape(-1, d), ctx.reshape(-1, d),
                               self.wo.weight.t()).view(b, t, d), dloss, metrics
        return self.wo(ctx), dloss, metrics


class MLP(nn.Module):
    def __init__(self, d: int, dff: int):
        super().__init__()
        self.w_gate = nn.Linear(d, dff, bias=False)
        self.w_up = nn.Linear(d, dff, bias=False)
        self.w_down = nn.Linear(dff, d, bias=False)
        self.gamma_ffn = nn.Parameter(torch.ones(d))

    def _down(self, x, hidden, residual):
        """w_down(hidden) + residual in one addmm (avoids a separate add)."""
        if residual is None:
            return self.w_down(hidden)
        b, t, d = x.shape
        return torch.addmm(residual.reshape(-1, d), hidden.reshape(-1, hidden.size(-1)),
                           self.w_down.weight.t()).view(b, t, d)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        z = rms_norm_mul(x, self.gamma_ffn)
        a, b = self.w_gate(z), self.w_up(z)
        if USE_TRITON and a.is_cuda and a.dtype == torch.float16:
            hidden = _swi.swiglu_mul_t(a, b)
        else:
            hidden = F.silu(a) * b
        return self._down(x, hidden, residual)


class PCZMLP(MLP):
    """PCZ-simple: x + g * w_down[(w_gate z)^2 - (w_up z)^2], z = RMSNormMul(x, gamma_ffn).

    Same 3*dff*d parameters and same tensor shapes as MLP (SwiGLU); only the
    per-element nonlinearity and fan-in init differ. dff=2048 vs d=768 gives
    initial ‖Δ‖/‖X‖ ≈ 0.21 (u,v ~ N(0,1), D ~ RMS sqrt(2), w_down ~ 0.15/sqrt(dff)).
    """
    def __init__(self, d: int, dff: int):
        super().__init__(d, dff)
        self.g = nn.Parameter(torch.ones(()))
        self.init_scale()

    def init_scale(self):
        # Fan-in init; must be re-applied after GPT._init_weights (uniform -0.1..0.1).
        nn.init.normal_(self.w_gate.weight, 0, self.w_gate.in_features ** -0.5)
        nn.init.normal_(self.w_up.weight, 0, self.w_up.in_features ** -0.5)
        nn.init.normal_(self.w_down.weight, 0, 0.15 * self.w_down.in_features ** -0.5)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        z = rms_norm_mul(x, self.gamma_ffn)
        u = self.w_gate(z)
        v = self.w_up(z)
        if USE_TRITON and u.is_cuda and u.dtype == torch.float16 and u.shape[-1] == 2048:
            hidden = _top.pcz_core_t(u, v, self.g)
        else:
            hidden = self.g * (u * u - v * v)
        return self._down(x, hidden, residual)


class Block(nn.Module):
    def __init__(self, d: int, h: int, dff: int, ffn_op: str = "swiglu",
                 kv_h: int | None = None, use_retriever: bool = True):
        super().__init__()
        self.attn = Attention(d, h, kv_h=kv_h, use_retriever=use_retriever)
        self.mlp = PCZMLP(d, dff) if ffn_op == "pcz" else MLP(d, dff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor | None = None,
                sin: torch.Tensor | None = None, stage: str = "dense",
                topk: int = 128):
        x, dloss, metrics = self.attn(x, cos, sin, residual=x, stage=stage, topk=topk)
        return self.mlp(x, residual=x), dloss, metrics


class GPT(nn.Module):
    def __init__(self, arch: str = "mix", vocab_size: int = 24576):
        super().__init__()
        if arch not in ARCH_PRESETS:
            raise ValueError(f"unknown arch {arch!r}: expected tradition or mix")
        p = ARCH_PRESETS[arch]
        hidden_dim, head_num, kv_heads = p["d"], p["heads"], p["kv_heads"]
        dff, blocks, ffn_op, full_every = p["dff"], p["blocks"], p["ffn_op"], p["full_every"]
        self.arch = arch
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.head_num = head_num
        self.kv_heads = kv_heads
        self.dff = dff
        self.blocks = blocks
        self.last_aux = None
        # Separate distillation loss: never added to the LM loss returned by
        # forward(), so train.py can backward them independently.
        self.last_distill_loss = None
        self.emb = nn.Embedding(vocab_size, hidden_dim)
        # mix: groups of 2 sparse-retriever + 1 full dense GQA layer
        # (15 -> 5 groups). tradition: all full dense, no retriever.
        layers = []
        for i in range(blocks):
            full_layer = full_every > 0 and (i + 1) % full_every == 0
            layers.append(Block(
                hidden_dim, head_num, dff, ffn_op,
                kv_h=kv_heads,
                use_retriever=full_every > 0 and not full_layer,
            ))
        self.layers = nn.ModuleList(layers)
        self.gamma_final = nn.Parameter(torch.ones(hidden_dim))
        # Precomputed once for all layers/q/k; persistent=False keeps ckpt keys unchanged.
        rc, rs = build_rope(16384, hidden_dim // head_num)
        self.register_buffer("_rope_cos", rc, persistent=False)
        self.register_buffer("_rope_sin", rs, persistent=False)
        self.apply(self._init_weights)
        # gammas must start at 1.0 (not uniform)
        for name, p in self.named_parameters():
            if name.endswith("gamma_attn") or name.endswith("gamma_ffn") or name == "gamma_final":
                nn.init.ones_(p)
        if ffn_op == "pcz":
            # _init_weights used uniform(-0.1,0.1), which would blow up u^2-v^2 at dff=2048
            for blk in self.layers:
                blk.mlp.init_scale()

    def _init_weights(self, m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.uniform_(m.weight, -0.1, 0.1)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None,
                stage: str = "dense", topk: int = 128):
        x = self.emb(input_ids)  # [B, T, D]
        t = x.size(1)
        cos, sin = self._rope_cos[:t], self._rope_sin[:t]
        # Retriever CE is kept as a separate loss graph (not added to LM CE).
        # Average over the retriever-bearing layers only; no extra coefficient
        # is needed because AdamW + independent grad clipping normalise scale.
        n_ret = sum(1 for layer in self.layers if layer.attn.retriever is not None)
        coef_per_layer = 1.0 / max(1, n_ret)
        dloss_sum = None
        aux = []
        for layer in self.layers:
            x, dloss, metrics = layer(x, cos, sin, stage=stage, topk=topk)
            if dloss.requires_grad:
                # build the graph lazily: dense stages never need a zero term
                term = dloss * coef_per_layer
                dloss_sum = term if dloss_sum is None else dloss_sum + term
            if metrics is not None:
                aux.append(metrics)
        self.last_aux = ({k: torch.stack([m[k] for m in aux]).mean()
                          for k in aux[0]} if aux else None)
        self.last_distill_loss = dloss_sum
        z = rms_norm_mul(x, self.gamma_final)
        if targets is None:
            return F.linear(z, self.emb.weight), None  # tied: [B, T, V]
        logits = F.linear(z, self.emb.weight)
        # PyTorch CE on fp16 logits materializes a fp32 [B*T,V] log_softmax
        # buffer (~503 MB) in forward and re-reads it in backward. The fused
        # Triton CE stores only per-row (max, 1/sum) stats and recomputes
        # the softmax in backward; loss matches fp32 CE to 0 and grad to 2.5e-5.
        if USE_TRITON and logits.is_cuda and logits.dtype == torch.float16:
            loss = _fce.fused_cross_entropy(logits, targets)
        else:
            loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size),
                                   targets.reshape(-1))
        return None, loss

    @torch.no_grad()
    def generate(self, prompt: list[int], max_new: int = 80, ctx_len: int = 512,
                 temperature: float = 1.0, top_k: int = 50, top_p: float = 0.9,
                 rep_pen: float = 1.1, greedy: bool = False) -> list[int]:
        seq = list(prompt)
        self.eval()
        for _ in range(max_new):
            s = seq[-ctx_len:] if len(seq) > ctx_len else seq
            ids = torch.tensor([s], device=self.emb.weight.device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.emb.weight.is_cuda):
                logits, _ = self(ids)
            lg = logits[0, -1].float()
            if rep_pen != 1.0:
                for t in set(seq):
                    lg[t] = lg[t] / rep_pen if lg[t] > 0 else lg[t] * rep_pen
            if greedy or temperature <= 0:
                nxt = int(torch.argmax(lg))
                if nxt == 1:  # <|eos|>
                    break
                seq.append(nxt)
                continue
            lg = lg / temperature
            if top_k > 0:
                k = min(top_k, lg.numel())
                v, _ = torch.topk(lg, k)
                lg[lg < v[-1]] = float("-inf")
            probs = torch.softmax(lg, dim=-1)
            if top_p > 0:
                ps, idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(ps, dim=-1)
                cut = max(1, int(torch.searchsorted(cum, top_p)) + 1)
                lg[idx[cut:]] = float("-inf")
                probs = torch.softmax(lg, dim=-1)
            nxt = int(torch.multinomial(probs, 1))
            if nxt == 1:  # <|eos|>
                break
            seq.append(nxt)
        self.train()
        return seq
