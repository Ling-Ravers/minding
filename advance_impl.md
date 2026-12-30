# advance_impl.md — Sparse attention and PCZ: implementation, evidence, and limitations

This is the second document for the `advance` branch. `advance.md` introduces the branch and states what the two new mechanisms do; here I describe how they are implemented, put the PCZ vs SwiGLU numbers we already collected on the table, list what has not been tested, and close with the disclaimer. Like `core.md`, this is written from my own perspective as notes on an exploration, not as a paper.

---

## 1. Sparse attention: implementation

### 1.1 What it needs to achieve

Full causal attention gives every query access to every earlier key, at $O(T^2)$ cost. A learned sparse attention wants to keep that reach — a token can still attend to a relevant token thousands of positions back — while paying only for a small number of selected key blocks. Two constraints make this non-trivial:

1. **Causality must be strict.** A query at position $i$ must never see a key at position $j > i$, including inside the block that contains $i$.
2. **Selection must be learned, not hand-patterned.** Fixed windows or strided patterns miss content-dependent long-range dependencies.

### 1.2 Dense teacher → block retriever

The implementation in `gpu/sparse_retriever.py` is a **dense-teacher distillation** scheme. Each layer has the normal dense GQA attention (8 query heads / 2 KV heads, $d_{\text{head}} = D/8 = 96$) plus a smaller retriever (4 query heads / 1 KV head) with its own $W_q^r, W_k^r$.

The frozen teacher is the current layer's dense attention score $S = QK^\top / \sqrt{d_h}$ (detached). Its causal softmax probability mass is summed over each 4-token key block and averaged over the query heads belonging to each KV group, producing a causal block-level distribution $P_{\text{blk}}[B, H_{\text{KV}}, T, \lceil T/4 \rceil]$. The retriever produces a distribution $R_{\text{grp}}$ of the same shape; training minimizes the cross-entropy between them.

Strict causality is handled by **cumulative causal block keys**. For block $b$ and offset $j \in \{0,1,2,3\}$,

$$
K_j[b] = \frac{1}{j+1}\sum_{m=0}^{j} K[4b+m],
$$

and a query at position $i$ inside block $b$ uses $j = \min(i - 4b,\, 3)$, with block $b$ legal only when $4b \le i$. RoPE is applied at the original token positions **before** averaging, since $\mathrm{RoPE}(4b) \neq \mathrm{RoPE}(4b+1)$ and averaging first would rotate the wrong angles. A naive full-block mean would let position $i = 4b$ read $K[4b+1..4b+3]$ through the diagonal block — leaking future tokens. The teacher's causal mask zeroes those entries automatically, so the two sides agree.

The retriever scores each block in Lightning-indexer style: sum $\mathrm{ReLU}(q_h \cdot K_j[b])$ over the query heads in each group, scale by $1/\sqrt{d_h}$, and mask out illegal blocks. Crucially, the retriever CE is a **separate loss graph** built from `z.detach()`: it updates only $W_q^r, W_k^r$ and never leaks into the main trunk or earlier layers. The top-k selection itself is non-differentiable, so it is only used at sparse-inference time, never during distillation.

---

## 2. PCZ: implementation

### 2.1 The operator

In `gpu/core_forward.py`, `PCZMLP` replaces the elementwise nonlinearity of the SwiGLU FFN with a difference of squares:

$$
z = \mathrm{RMSNorm}(x, \gamma_{\text{ffn}}), \quad
u = W_{\text{gate}} z,\quad v = W_{\text{up}} z,
$$

$$
\text{SwiGLU: } \quad h_{\text{swi}} = \mathrm{silu}(u) \odot v,
\qquad
\text{PCZ: } \quad h_{\text{pcz}} = g \cdot \left(u^2 - v^2\right),
$$

$$
y = x + W_{\text{down}} h .
$$

Here $g$ is a single learnable scalar per layer, initialized to 1. The key algebraic identity is

$$
u^2 - v^2 = (u + v) \odot (u - v),
$$

i.e. the gate and the value are strictly coupled through the same pair of projections, and the gradient does not pass through a saturating sigmoid gate. Equivalently, each output channel of $W_{\text{down}}(u^2 - v^2)$ is a full-rank indefinite quadratic form $h^\top A_j h$ in the normalized input $h$.

### 2.2 Why it is a drop-in replacement

Both FFNs have the same three weight matrices of shape $d \times d_{\text{ff}}$, $d \times d_{\text{ff}}$, $d_{\text{ff}} \times d$ and the same total parameter count $3 d_{\text{ff}} d$; the tensor shapes and GEMM workload are identical, so the asymptotic cost is the same $O(T d d_{\text{ff}})$. Only the elementwise nonlinearity and the initialization differ.

Initialization matters more than it looks: with a uniform $[-0.1, 0.1]$ init, $u^2 - v^2$ does not start at a sane scale. `PCZMLP.init_scale()` re-initializes after the default weight init with fan-in normal scales,

$$
W_{\text{gate}}, W_{\text{up}} \sim \mathcal{N}(0, d^{-1/2}), \qquad
W_{\text{down}} \sim \mathcal{N}(0, 0.15\,d_{\text{ff}}^{-1/2}),
$$

which for $d = 768,\ d_{\text{ff}} = 2048$ gives an initial $\|\Delta\| / \|X\| \approx 0.21$. On CUDA fp16, `triton_ops.pcz_core_t` fuses the squaring, subtraction, and scalar gain into one kernel.

---

## 3. PCZ vs SwiGLU: what the experiments say

All numbers below are from local experiments. **Loss values are only comparable within the same row/group** — different groups used different corpora, windows, or model sizes, so absolute numbers must not be compared across groups.

### 3.1 Small-model paired multi-seed comparison

30 independent paired seeds, strict pairing (same seed, same data window, same init stream), $d = 256$, 4 layers, 600 steps, SwiGLU vs PCZ-simple:

|            | mean final val loss | sd | paired result                                                                                 |
| ---------- | ------------------- | -- | --------------------------------------------------------------------------------------------- |
| SwiGLU     | 6.5773              | —  | baseline                                                                                      |
| PCZ-simple | 6.5468              | —  | **27 / 30 wins**, mean $\Delta = -0.0304$, sd $0.0361$, $t = -4.62$ ($df = 29$, $p < 0.0001$) |

The first single-seed 600-step run gave SwiGLU 6.6397 vs PCZ-simple 6.5606 ($\Delta = -0.079$). So the advantage is real but modest in expectation; the single-seed number was on the high side.

### 3.2 Ablations: what makes PCZ work

- Stripping the original PCZ-FFN down to just $x + g W_{\text{down}}(u^2 - v^2)$ improved it further (6.5722 → 6.5606). Removing the centering, the extra $|u|$ term, or making $g$ per-channel were all within $\pm 0.006$ noise; removing one of the two branches hurt (+0.016).
- Replacing the SwiGLU gate with an unbounded $g^2$ gate made it **worse** (6.7102, +0.070). So the win is not simply "unbounded gate".
- 16 structural variants and 4 further operator designs from a separate derivation round all failed to beat PCZ-simple (best 6.5789).
- 12 outlier-suppression variants (clipping, tanh, sech, extra norm) made loss monotonically worse as suppression strengthened. The heavy tail is not noise to be cleaned up — it is signal the indefinite quadratic form uses. This is also why no activation clipping is applied in the production path.

### 3.3 Real-scale 6500-step comparison

$d = 768$, $d_{\text{ff}} = 2048$, 12 layers, 103.83M parameters, 6500 steps, same training setup, fixed-window evaluation:

|        | val loss                 | perplexity | throughput (B=5, T=1024, fp16, Triton on) | peak memory  |
| ------ | ------------------------ | ---------- | ----------------------------------------- | ------------ |
| SwiGLU | 2.7294 ± 0.0482 (SE)     | 15.32      | 31,926 tok/s                              | 5.83 GiB     |
| PCZ    | **2.6334 ± 0.0494 (SE)** | **13.92**  | 32,070 tok/s                              | **5.19 GiB** |

PCZ is lower by 0.0960 loss (−3.52%) and −9.1% perplexity, with essentially identical throughput and about 0.64 GiB less memory. On the 15-layer / 113.76M config at B=5, T=2048, both measure 34.1k tok/s — the FFN nonlinearity is not the bottleneck, so most of the speed gain in this codebase came from fusing RMSNorm, RoPE, and the attention/FFN add paths rather than from PCZ itself.

### 3.4 NVFP4 weight QAT (proxy)

Simulated NVFP4 QAT on the three MLP weights (group-16 E2M1 codes + UE4M3 scales + global scale, straight-through estimator), $d = 256$, 4 layers, 600 steps, seeds 7 / 13 / 29 (12 runs total):

|                 | fp32 mean                        | NVFP4 mean                       | quant cost          |
| --------------- | -------------------------------- | -------------------------------- | ------------------- |
| SwiGLU          | 4.4881                           | 4.4788                           | +0.0093 (sd 0.0194) |
| PCZ-simple      | 4.4512                           | 4.4489                           | +0.0023 (sd 0.0073) |
| paired PCZ gain | **+0.0369** (sd 0.0233, 3/3 > 0) | **+0.0298** (sd 0.0104, 3/3 > 0) | —                   |

The PCZ advantage survives NVFP4 weight quantization, and PCZ is less sensitive to the quantization itself. This is a weight-only quantization proxy, not an activation-quantization or end-to-end fp4 training result.

### 3.5 Sparse MoE convergence (proxy)

64 experts, top-8 routing, NVFP4 STE expert weights, auxiliary loss 0.01, 600 steps, single seed:

|            | final val loss | act p99   | gnorm max | spikes > 5× | eff. experts | max load |
| ---------- | -------------- | --------- | --------- | ----------- | ------------ | -------- |
| SwiGLU MoE | 4.3452         | 2.6 – 3.0 | 4.34      | 3           | 26.5         | 0.129    |
| PCZ MoE    | **4.2317**     | 7.2 – 7.8 | 7.13      | 6           | 28.6         | 0.103    |

PCZ leads by 0.1134 and the router load is more balanced, but its expert activations have a ~2.8× heavier tail and more gradient spikes. Validation loss decreased monotonically in both runs with no rebound, so there was no divergence or router collapse within this 600-step proxy — but the tail is the main risk flag for larger models.

---


## 4. What is still missing

These are the honest gaps, and the natural things to test next:

- **Sparse attention has no apples-to-apples benchmark yet.** The mechanism is implemented and wired into `mix` (forward/backward and end-to-end training verified), but I have not measured its recall@128 or throughput against dense FlashAttention or against mainstream sparse schemes (Quest, SnapKV, QSA, etc.) at long context, nor its loss curve over a full training run with sparsity enabled.
- **No large-model or long-context validation.** The largest PCZ run here is 103.83M / 6500 steps; the QAT and MoE proxies are 4-layer, 600-step models. Nothing here demonstrates behavior at 7B+ parameters or 32k–256k context.
- **PCZ stability is only checked at small scale.** Heavy-tailed activations and gradient spikes are visible in the MoE proxy; long-run stability under AdamW, learning-rate schedules, and fp8/NVFP4 *activation* quantization (not just weight quantization) remains untested.
- **MoE proxy is a single seed with 64 experts**, not 128, and without the full attention stack of a production model.
- **No public benchmark scores.** No MMLU / standard perplexity benchmarks; all numbers are internal loss on the local corpus.

---

## 5. Disclaimer

- **Data source.** All experiments use a locally assembled BPE corpus (`data/pretrain_plus_current.bpe.u16`, ~545M tokens: a local text collection plus contemporary official documentation and self-written Chinese/English surveys and Q\&A, with the added portion repeated to reach ~6.8% of the mix). It is not a standard public benchmark, and it was not subjected to rigorous deduplication or quality filtering. Every number above comes from local logs on this machine, not from a reproducible public evaluation.
- **Purpose.** These are small-scale feasibility checks, not evidence that either mechanism will scale. There is no large-model training condition available here, so nothing in this document should be read as a result for a production-sized model.
- **Potential risks.** PCZ's unbounded quadratic nonlinearity produces heavy activation tails and gradient spikes; it may destabilize training at larger width/depth or under activation quantization. The learned block retriever depends on teacher distillation quality and top-k recall — a bad retrieval step can silently degrade long-range modeling. Combining both mechanisms with MoE routing, low-precision kernels, and long context is untested and could interact in unforeseen ways.
- **Personal notes.** This is a record of my own understanding and experiments while exploring Transformer architectures, not rigorous research, a formal derivation, or a specification of any production system. Consult the original papers and the actual source code for authoritative details.
