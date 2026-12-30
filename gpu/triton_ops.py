"""Fused Triton kernels for the three bandwidth-bound elementwise stages.

Mathematical semantics are identical to the PyTorch path in model.py:
  K1 rms_norm_mul : y = (x / rms(x)) * gamma, cast back to activation dtype
  K2 rope_qk      : adjacent even/odd pair rotation on packed QKV (q and k)
  K3 pcz_core     : g * (u^2 - v^2)

Each kernel is wrapped in torch.autograd.Function with an explicit Triton
backward so gradients stay connected; no parameters or state_dict keys change.
On Windows without MSVC, triton-windows needs two environment shims:
  - TRITON_LIBCUDA_PATH -> bundled cuda.lib (x64 subdir)
  - normalize_path returns plain (non \\?\\) paths for MinGW gcc
"""
import os

HAS_TRITON = False
try:
    import importlib.util
    _spec = importlib.util.find_spec("triton")
    if _spec and _spec.origin and os.name == "nt":
        _cuda_lib = os.path.join(os.path.dirname(_spec.origin), "backends", "nvidia", "lib", "x64")
        if os.path.isdir(_cuda_lib):
            os.environ.setdefault("TRITON_LIBCUDA_PATH", _cuda_lib)

    # Triton 3.9 defaults FP fusion to enabled but warns when unset; 3.10 will
    # flip the default. Pin it to 1 so kernel math/perf stay identical across upgrades.
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    import torch
    import triton
    import triton.language as tl
    if os.name == "nt":
        import triton.runtime.build as _tb
        # triton-windows prepends \\?\ for MSVC; MinGW gcc cannot open that path.
        _tb.normalize_path = os.path.abspath
        _tb.get_8dot3_short_path = os.path.abspath
    HAS_TRITON = True
except Exception as _e:  # noqa: BLE001 - graceful fallback to PyTorch path
    print(f"[triton_ops] disabled, using PyTorch kernels: {_e}", flush=True)
    HAS_TRITON = False

if HAS_TRITON:
    @triton.jit
    def _k1_fwd(X, G, Y, M, eps,
                BLOCK_M: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BD)
        mask = (rows[:, None] < M) & (cols[None, :] < D)
        x = tl.load(X + rows[:, None] * D + cols, mask=mask, other=0).to(tl.float32)
        g = tl.load(G + cols, mask=cols < D, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
        tl.store(Y + rows[:, None] * D + cols,
                 (x * inv[:, None] * g[None, :]).to(tl.float16), mask=mask)

    @triton.jit
    def _k1_bwd(X, G, DY, DX, DG, M, eps,
                BLOCK_M: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BD)
        mask = (rows[:, None] < M) & (cols[None, :] < D)
        off = rows[:, None] * D + cols
        x = tl.load(X + off, mask=mask, other=0).to(tl.float32)
        g = tl.load(G + cols, mask=cols < D, other=0).to(tl.float32)
        dy = tl.load(DY + off, mask=mask, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
        xhat = x * inv[:, None]
        u = dy * g[None, :]
        s = tl.sum(u * xhat, axis=1) / D
        tl.store(DX + off, (inv[:, None] * (u - xhat * s[:, None])).to(tl.float16), mask=mask)
        tl.atomic_add(DG + cols, tl.sum(dy * xhat, axis=0), mask=cols < D)

    # GQA generalize: Q has HQ heads, K/V have HKV heads. Rows are packed as
    # Q|K|V on input and Q|K on output, so one Triton launch handles both groups
    # with different head counts. DH=96 (768/8) is not a power of two, so vectors
    # are padded to BD=next_power_of_2(DH); tl.split/tl.interleave need even,
    # power-of-2 shapes and the mask drops the padded lanes.
    @triton.jit
    def _rope_rot(DQK, COS, SIN, DQKV, T, M,
                  HQ: tl.constexpr, HKV: tl.constexpr,
                  DH: tl.constexpr, HALF: tl.constexpr,
                  BD: tl.constexpr, BHALF: tl.constexpr, BT: tl.constexpr,
                  # fwd: rotate Q|K by exp(i*theta); bwd: adjoint (R(-theta)) from dQ|dK
                  OUT3: tl.constexpr):
        pid, h, which = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        n_heads = HQ if which == 0 else HKV
        if h >= n_heads:
            return
        rows = pid * BT + tl.arange(0, BT)
        pos = rows % T
        j = tl.arange(0, BHALF)
        full = tl.arange(0, BD)
        jmask = j[None, :] < HALF
        mask = (rows[:, None] < M) & (full[None, :] < DH)
        c = tl.load(COS + pos[:, None] * HALF + j[None, :], mask=jmask & (rows[:, None] < M), other=0).to(tl.float32)
        s = tl.load(SIN + pos[:, None] * HALF + j[None, :], mask=jmask & (rows[:, None] < M), other=0).to(tl.float32)
        head_off = h * DH + (0 if which == 0 else HQ * DH)
        src_w = (HQ + 2 * HKV) if OUT3 else (HQ + HKV)
        src = rows[:, None] * (src_w * DH) + head_off
        x = tl.load(DQK + src + full[None, :], mask=mask, other=0).to(tl.float32)
        x0, x1 = tl.split(tl.reshape(x, (BT, BHALF, 2)))
        if OUT3:
            # forward: (x0*c - x1*s, x0*s + x1*c) = R(theta) x
            out = tl.interleave(x0 * c - x1 * s, x0 * s + x1 * c).to(tl.float16)
        else:
            # backward: adjoint rotation with -sin: R(theta)^T d = R(-theta) d
            out = tl.interleave(x0 * c + x1 * s, -x0 * s + x1 * c).to(tl.float16)
        dst_w = (HQ + HKV) if OUT3 else (HQ + 2 * HKV)
        dst = rows[:, None] * (dst_w * DH) + head_off
        tl.store(DQKV + dst + full[None, :], out, mask=mask)

    @triton.jit
    def _k2_fwd(QKV, QK, COS, SIN, T, M,
                HQ: tl.constexpr, HKV: tl.constexpr,
                DH: tl.constexpr, HALF: tl.constexpr,
                BD: tl.constexpr, BHALF: tl.constexpr, BT: tl.constexpr):
        _rope_rot(QKV, COS, SIN, QK, T, M, HQ, HKV, DH, HALF, BD, BHALF, BT, True)

    @triton.jit
    def _k2_bwd(DQK, COS, SIN, DQKV, T, M,
                HQ: tl.constexpr, HKV: tl.constexpr,
                DH: tl.constexpr, HALF: tl.constexpr,
                BD: tl.constexpr, BHALF: tl.constexpr, BT: tl.constexpr):
        _rope_rot(DQK, COS, SIN, DQKV, T, M, HQ, HKV, DH, HALF, BD, BHALF, BT, False)

    @triton.jit
    def _k3_fwd(U, V, G, H, M, N, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        off = row * N + cols
        u = tl.load(U + off, mask=mask, other=0).to(tl.float32)
        v = tl.load(V + off, mask=mask, other=0).to(tl.float32)
        g = tl.load(G).to(tl.float32)
        tl.store(H + off, (g * (u * u - v * v)).to(tl.float16), mask=mask)

    @triton.jit
    def _k3_bwd(U, V, G, DY, DU, DV, DG, M, N, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        off = row * N + cols
        u = tl.load(U + off, mask=mask, other=0).to(tl.float32)
        v = tl.load(V + off, mask=mask, other=0).to(tl.float32)
        dy = tl.load(DY + off, mask=mask, other=0).to(tl.float32)
        g = tl.load(G).to(tl.float32)
        tl.store(DU + off, (2.0 * u * g * dy).to(tl.float16), mask=mask)
        tl.store(DV + off, (-2.0 * v * g * dy).to(tl.float16), mask=mask)
        tl.atomic_add(DG, tl.sum(dy * (u * u - v * v), axis=0))

    class _K1(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, gamma, eps):
            shape = x.shape
            h = x.reshape(-1, shape[-1])
            y = torch.empty_like(h)
            _k1_fwd[(triton.cdiv(h.size(0), 16),)](
                h, gamma, y, h.size(0), eps, BLOCK_M=16, D=h.size(1), BD=1024, num_warps=4)
            ctx.save_for_backward(h, gamma)
            ctx.eps = eps
            return y.view(shape)

        @staticmethod
        def backward(ctx, dy):
            x, gamma = ctx.saved_tensors
            dx = torch.empty_like(x)
            dg32 = torch.zeros(x.size(1), device=x.device, dtype=torch.float32)
            # BLOCK_M=4 / 4 warps: the backward tile holds x, dy, xhat, u in
            # fp32, so 16 rows x BD=1024 needs 128 regs/thread and spills
            # (264 us vs 31 us at 4 rows, scripts/_tune_k1.py). Forward is
            # fine at 16 rows / 8 warps.
            _k1_bwd[(triton.cdiv(x.size(0), 4),)](
                x, gamma, dy.reshape_as(x), dx, dg32, x.size(0), ctx.eps,
                BLOCK_M=4, D=x.size(1), BD=1024, num_warps=4)
            return dx.reshape(dy.shape), dg32.to(gamma.dtype), None

    class _K2(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qkv, cos, sin, hq, hkv):
            # qkv: [B, T, (HQ + 2*HKV) * DH] = packed Q|K|V
            b, t, wide = qkv.shape
            dh = cos.shape[1] * 2
            assert wide == (hq + 2 * hkv) * dh
            m = b * t
            bd = triton.next_power_of_2(dh)
            qk = torch.empty((b, t, (hq + hkv) * dh), device=qkv.device, dtype=qkv.dtype)
            _k2_fwd[(triton.cdiv(m, 16), max(hq, hkv), 2)](
                qkv, qk, cos, sin, t, m, HQ=hq, HKV=hkv,
                DH=dh, HALF=dh // 2, BD=bd, BHALF=bd // 2, BT=16, num_warps=4)
            ctx.save_for_backward(cos, sin)
            ctx.hq, ctx.hkv = hq, hkv
            q = qk[:, :, :hq * dh].view(b, t, hq, dh).permute(0, 2, 1, 3)
            k = qk[:, :, hq * dh:].view(b, t, hkv, dh).permute(0, 2, 1, 3)
            return q, k

        @staticmethod
        def backward(ctx, dq, dk):
            cos, sin = ctx.saved_tensors
            hq, hkv = ctx.hq, ctx.hkv
            b, _, t, dh = dq.shape
            bd = triton.next_power_of_2(dh)
            dqk = torch.cat((dq.permute(0, 2, 1, 3).reshape(b, t, hq * dh),
                             dk.permute(0, 2, 1, 3).reshape(b, t, hkv * dh)), dim=2)
            dqkv = torch.zeros((b, t, (hq + 2 * hkv) * dh), device=dq.device, dtype=dq.dtype)
            _k2_bwd[(triton.cdiv(b * t, 16), max(hq, hkv), 2)](
                dqk, cos, sin, dqkv, t, b * t, HQ=hq, HKV=hkv,
                DH=dh, HALF=dh // 2, BD=bd, BHALF=bd // 2, BT=16, num_warps=4)
            return dqkv, None, None, None, None

    class _K3(torch.autograd.Function):
        @staticmethod
        def forward(ctx, u, v, g):
            shape = u.shape
            u2, v2 = u.reshape(-1, shape[-1]), v.reshape(-1, shape[-1])
            out = torch.empty_like(u2)
            _k3_fwd[(u2.size(0),)](u2, v2, g, out, u2.size(0), u2.size(1),
                                   BLOCK_N=2048, num_warps=8)
            ctx.save_for_backward(u2, v2, g)
            return out.view(shape)

        @staticmethod
        def backward(ctx, dh):
            u, v, g = ctx.saved_tensors
            du, dv = torch.empty_like(u), torch.empty_like(v)
            dg32 = torch.zeros((), device=u.device, dtype=torch.float32)
            _k3_bwd[(u.size(0),)](u, v, g, dh.reshape_as(u), du, dv, dg32,
                                  u.size(0), u.size(1), BLOCK_N=2048, num_warps=8)
            return du.reshape(dh.shape), dv.reshape(dh.shape), dg32.to(g.dtype)

    def rms_norm_mul_t(x, gamma, eps):
        return _K1.apply(x, gamma, eps)

    def rope_qk_t(qkv, cos, sin, hq, hkv):
        return _K2.apply(qkv, cos, sin, hq, hkv)

    def pcz_core_t(u, v, g):
        return _K3.apply(u, v, g)
