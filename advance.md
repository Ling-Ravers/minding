# advance.md — About the `advance` branch

**In summary:** `advance` is the PyTorch/GPU playground of this project. Instead of implementing operators by hand, it builds on `torch.nn` and Triton so experiments can be run on a GPU; on top of the classic dense Transformer it adds two mechanisms — a learned sparse attention and a PCZ-based FFN — which are combined in the `mix` preset. This document only describes what the branch is and what those two mechanisms *do*. Their implementation and the experimental evidence are in the second document, `advance_impl.md`.

---

## 1. The biggest change: PyTorch and the GPU ecosystem

`master` is a CPU baseline written in Rust, where every operator — forward and backward — is implemented explicitly so that the whole computation can be read line by line. `advance` takes the opposite stance: it uses the PyTorch ecosystem (`torch.nn`, `torch.nn.functional`, `F.scaled_dot_product_attention`, `AdamW`, AMP) with Triton kernels only where a fused path is needed for speed.

Consequences:

- There is no operator-by-operator explanation or hand-written backward derivation here. For the theoretical walkthrough of the dense Transformer, see `core.md` (which describes the `master` model).
- The model lives in `gpu/core_forward.py` with two architecture presets: `tradition` (12 dense GQA layers + SwiGLU FFN) and `mix` (15 layers, grouped as 2 sparse-retriever + 1 full dense GQA, with PCZ FFN).
- The branch is pure Python; the old Rust entry point and Rust offline tools have been removed.

## 2. Two new mechanisms

### 2.1 Sparse attention (sparse atten)

Dense self-attention compares every query position against every key position, so its cost grows quadratically with sequence length. Sparse attention keeps the same *function* — letting a token gather information from earlier tokens — but restricts each query to a small, content-selected subset of keys instead of the whole history. The intended benefit is that long-context attention no longer has to pay the full $O(T^2)$ price, while still being able to reach distant relevant tokens rather than only a fixed local window.

How the subset is chosen and how it is trained is left to `advance_impl.md`.

### 2.2 PCZ-based FFN

The FFN acts on each token position independently, after attention has mixed information between positions. `tradition` uses SwiGLU, a gated two-branch FFN. `mix` replaces the per-element nonlinearity with **PCZ-simple**, built around a difference of squares:

$$
x + g \cdot W_{\text{down}}\left[(W_{\text{gate}} z)^2 - (W_{\text{up}} z)^2\right],
\qquad z = \mathrm{RMSNorm}(x).
$$

It keeps the same three weight matrices and the same parameter count as SwiGLU; only the elementwise nonlinearity and the initialization scale change. The idea is that the two projections share the same input and their squared difference forms a signed, unbounded quadratic interaction, rather than a one-sided sigmoid gate. Why this was chosen and how it compares against SwiGLU in our experiments are in `advance_impl.md` (the implementation section there is worth reading if you want the details).

---

## 3. Where to go next

- `core.md` — theory of the classic dense Transformer underlying both branches.
- `advance_impl.md` — implementation of sparse attention and PCZ, comparisons with SwiGLU, all experimental numbers, known limitations, and the disclaimer.
