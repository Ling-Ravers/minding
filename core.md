# core.md — How a dense Transformer language model works

These are theoretical notes on the classic dense Transformer, written to connect the whole picture from "here is some text" to "here is the next token" and to show why every operator exists. They are about the model, not about how to operate any particular piece of software.

---

## 1. Preface: what a Transformer language model is, to me

The closest analogy is a **phone keyboard app**. It quietly learns your typing habits — which words you pick, in what order — so when you type " good m", it puts "orning" first. What it is really doing is predicting the next character (or word) from the context you have already typed.

A language model does the same thing: given a sequence of tokens, it produces a **probability distribution over the entire vocabulary** for what comes next. Pick a token, append it, and repeat. Training is the "learning your habits" part, except instead of a few people's typing logs it uses massive amounts of text to adjust millions or billions of parameters until the predicted probabilities concentrate on the actual next token in the corpus.

Of course it is far more complex than a keyboard app: much longer context, vastly more parameters, and instead of n-gram frequency counts, layers of learned representations encode syntax, semantics, facts, and long-range dependencies. But **"predict the next token" is still the core**, and once you hold onto that, every operator below makes sense.

---

## 2. The skeleton, and why it beats CNN / RNN

Laid out, the forward pass of a dense Transformer is a short pipeline:

```
token ids ──▶ Embedding ──▶ [ Block × L ] ──▶ Final Norm ──▶ LM Head ──▶ logits ──▶ softmax

inside one Block:
  1. y = x + Attention(Norm(x))      # Norm → Q/K/V → RoPE → scaled causal attention → W_o
  2. z = y + FFN(Norm(y))            # Norm → SwiGLU → W_down
```

That is **embed → attention → FFN → lm head**, with $L$ blocks stacked on top of one residual stream. The attention sublayer finishes before the FFN starts: $y$, the output of the first residual addition, is the input to the second sublayer, so each block performs two additive updates **in sequence**, $y = x + F_{\text{attn}}(\mathrm{Norm}(x))$ and $z = y + F_{\text{ffn}}(\mathrm{Norm}(y))$. Only the two sublayers inside a block are residual; embedding, final norm, and the LM head are not.

Why this combination instead of a CNN or an RNN?

- **CNN** slides a fixed-size kernel over the sequence. It is good at local patterns and translation equivariance, but to let position 1 interact directly with position 200 you have to stack many layers so the receptive field grows gradually. Language is full of arbitrary-distance relationships — coreference, matching brackets, topic continuity — that a local window handles awkwardly.
- **RNN** carries a hidden state step by step through time. In principle it sees the whole history, but in practice long-range information decays through repeated recurrence, and step $t$ must wait for step $t-1$, so **training cannot parallelize along the sequence**.
- **Transformer** uses self-attention so any two positions compute their relevance directly in one step, and all positions are matrix-multiplied in parallel. The trade-off is that the attention matrix grows as $O(T^2)$ with sequence length — the price paid for full connectivity, and the reason so many sparse and linear attention variants exist.

One last note: this architecture is not limited to natural language. Cut an image into patches and you have ViT; frame speech waveforms the same way; the same "pairwise interaction within a set" pattern shows up in multimodal models, protein sequences, graph structures, and decision sequences in reinforcement learning. Language just happens to be the application that fits it best.

---

## 3. How a model is trained

**In summary:** the network is a **stack of residual updates** $y = x + F(x)$ threaded through its blocks as one residual stream. At every position, the stream ends in a probability distribution over the vocabulary; training takes the cross-entropy between that distribution and the one-hot target distribution (probability $1$ on the true next token, $0$ elsewhere), and backpropagates the resulting scalar loss through the network — with the identity shortcut of every residual connection giving gradients a direct path — to the weights. Everything below is an unpacking of that sentence.

Training is maximum likelihood over a corpus, implemented one window at a time.

1. **Data and targets.** Encode the text into a stream of integer token IDs. Cut windows of length $T+1$: the first $T$ tokens are the input $x$, and the last $T$ tokens are the targets $t$. Position $n$ is supervised to predict the token immediately to its right. This is *teacher forcing* — the ground truth for every position comes from the corpus, not from the model's own earlier guesses.
2. **Forward.** Run the pipeline of Section 2 to obtain logits $\ell_{n,j}$ for every position $n$ and every vocabulary token $j$, and turn them into probabilities $p_n = \mathrm{softmax}(\ell_n)$. Because every target is a one-hot vector $t_n$ (1 at the true next token, 0 elsewhere), the cross-entropy between the predicted distribution and the target distribution collapses to a single negative log-probability:

$$
H(t_n, p_n) = -\sum_{j=1}^{V} t_{n,j}\ln p_{n,j} = -\ln p_{n,t_n}.
$$

Averaging over all $N$ positions in the batch gives the loss

$$
L = -\frac{1}{N}\sum_{n=1}^{N}\ln \mathrm{softmax}(\ell_n)_{t_n},
$$

which is numerically evaluated in a log-sum-exp form so that $\ln\mathrm{softmax}$ never has to materialize tiny probabilities (Section 5.9).

1. **Backward.** Seed the loss node with $\mathrm{d}L/\mathrm{d}L = 1$ and apply the chain rule in reverse through the computation graph. At a residual addition $y = x + F(x)$, the local derivative is

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x},
$$

so the gradient splits: one copy passes straight back along the identity shortcut, and one passes through the sublayer $F$. That identity path is what makes deep stacks trainable — gradients are not forced to be repeatedly multiplied by sublayer Jacobians, which would otherwise vanish or explode. Where several paths meet (the residual sum, or a shared embedding / LM head table), their gradient contributions are **added**.

1. **Update.** Backpropagation produces gradients $\partial L/\partial w$ for every parameter $w$ — embedding, Q/K/V and output projections, normalization scales, and FFN weights. An optimizer then changes the weights, e.g. plain gradient descent

$$
w \leftarrow w - \eta\,\frac{\partial L}{\partial w},
$$

with learning rate $\eta$. Only this step modifies the parameters; the backward pass itself only computes gradients. Clear the intermediate activations and gradients, take the next window, and repeat.

---

## 4. One block: why each operator exists

Follow a single block from input to output. Only the core operators are discussed here; pure dimension bookkeeping (reshape, permute, transpose, broadcast) does not change any values and is left out.

### 4.1 Embedding — turning integer IDs into vectors

Tokens are integers and cannot be matrix-multiplied directly. Embedding is a learnable lookup table of shape $[V, D]$ whose row $t$ is the vector for token $t$. It is **tied** with the LM head at the end: input and output share the same coordinate system, which saves parameters and keeps the representations aligned.

### 4.2 RMSNorm — keeping the scale under control

Residual additions keep accumulating, so activation magnitudes can drift from layer to layer and destabilize deep training. RMSNorm rescales each token vector by its root-mean-square and multiplies by a learnable per-dimension $\gamma$ (typically initialized to 1). It skips mean subtraction, so it is cheaper than LayerNorm. Placed before attention and the FFN (pre-norm), it leaves the residual trunk as a clean identity path.

### 4.3 Q / K / V projections — asking three questions of one vector

Self-attention needs to answer three things: *what am I looking for* (Q), *what do I offer to others* (K), and *what do I take away from others* (V). Each is a learnable linear projection of the same normalized vector $s$. Projecting into three roles gives attention something to learn instead of a fixed similarity.

### 4.4 RoPE — giving attention a sense of order

Self-attention alone is permutation-invariant: shuffle the sequence and $QK^\top$ is unchanged. RoPE rotates adjacent coordinate pairs inside each head by an angle proportional to position $p$, at frequencies that decay across the head dimension. The inner product of a Q at position $p$ and a K at position $q$ then depends only on their **relative offset** $p-q$: order is encoded without breaking translation invariance. Only Q and K are rotated; V is untouched.

### 4.5 Scaled causal self-attention — the heart of the block

Compute $QK^\top$ for relevance between every pair of positions, divide by $\sqrt{d_h}$ so high-dimensional dot products do not saturate the softmax, mask out future positions ($j > i$) so position $i$ can only see $0 \dots i$ — the condition that makes autoregressive generation valid — then take a softmax and use the weights to sum V.

### 4.6 Residual connections — making depth trainable

The attention output goes through a linear projection $W_o$ and is added straight back to $x$. The residual gives gradients a shortcut with no nonlinearity in the way, and lets each layer learn only a *correction* to the identity rather than a full transformation from scratch. The FFN has the same shortcut after it.

### 4.7 SwiGLU FFN — per-position computation and nonlinearity

Attention moves information **between** tokens; the FFN transforms each position **independently**. One linear branch passes through swish (the gate), another is linearly scaled (the up branch), they are multiplied elementwise, and $W_{\text{down}}$ projects back to $D$ dimensions. Gating lets the network open or close feature channels selectively per position, and this is where most of the model's parameters and expressive power live.


### 4.8 Final norm + tied LM head — emitting vocabulary scores

After all blocks, one last normalization followed by a multiplication with the transpose of the embedding table $E$ produces logits $\ell_{n,j}$: the unnormalized score for token $j$ following position $n$. A softmax turns each row into a probability distribution $p_n$ over the vocabulary. Everything needed to "predict the next token" is now on the table.

### 4.9 Cross-entropy — turning scores into a loss

For each position, compare $p_n$ with the one-hot target distribution and take the mean negative log-probability of the true next token. That scalar $L$ is where backpropagation starts.

---

## 5. Forward and backward equations

Notation: batch size $B$, sequence length $T$, hidden dimension $D$, heads $H$, head dimension $d_h = D/H$, vocabulary $V$, FFN width $d_{\mathrm{ff}}$, $N = B\cdot T$, a small constant $\varepsilon > 0$, and learning rate $\eta$. Within a block, $x$ is the incoming residual stream, $y$ is the stream after the attention residual addition, and $z$ is the stream after the FFN residual addition; other letters below are local to their subsection. Write $\mathrm{d}x = \partial L / \partial x$ for the gradient flowing back into $x$. Backward walks nodes in reverse order and **sums** gradients when a node has multiple consumers.

### 5.1 Embedding

Forward, with $E \in \mathbb{R}^{V\times D}$ and $x_n \in \{0,\dots,V-1\}$:

$$
Y_{n,:} = E_{x_n,:}, \qquad Y \in \mathbb{R}^{N\times D}.
$$

Backward is a scatter-add into the rows that were looked up:

$$
\mathrm{d}E_{t,:} = \sum_{n\,:\,x_n = t} \mathrm{d}Y_{n,:}.
$$

### 5.2 RMSNormMul

Forward, for each row $x_i \in \mathbb{R}^D$:

$$
r_i = \sqrt{\frac{1}{D}\sum_{j=1}^{D} x_{i,j}^2 + \varepsilon},
\qquad
a_{i,j} = \frac{x_{i,j}}{r_i}\,\gamma_j .
$$

Backward, letting $g_{i,j} = \mathrm{d}a_{i,j}\,\gamma_j$ and $c_i = \sum_{k=1}^{D} g_{i,k}\,x_{i,k}$:

$$
\mathrm{d}x_{i,j} = \frac{g_{i,j}}{r_i} - \frac{x_{i,j}\,c_i}{r_i^3 D},
\qquad
\mathrm{d}\gamma_j = \sum_{i=1}^{N} \mathrm{d}a_{i,j}\,\frac{x_{i,j}}{r_i}.
$$

### 5.3 Linear projection

Forward, $X \in \mathbb{R}^{N\times D}$, $W \in \mathbb{R}^{D\times M}$:

$$
Z = XW, \qquad Z \in \mathbb{R}^{N\times M}.
$$

Backward is two matrix products:

$$
\mathrm{d}X = \mathrm{d}Z\,W^\top,
\qquad
\mathrm{d}W = X^\top\,\mathrm{d}Z .
$$

The Q/K/V projections, $W_o$, $W_{\text{gate}}$, $W_{\text{up}}$, $W_{\text{down}}$, and the tied LM head all reuse this single rule.

### 5.4 RoPE

For position $p$ and frequency index $i$:

$$
\theta_i = 10000^{-2i/d_h}, \qquad \alpha_{p,i} = p\,\theta_i,
$$

$$
\begin{pmatrix}
q_{2i}^{(p)} \\
q_{2i+1}^{(p)}
\end{pmatrix}
\ \longleftarrow\
R(\alpha_{p,i})
\begin{pmatrix}
q_{2i}^{(p)} \\
q_{2i+1}^{(p)}
\end{pmatrix},
\qquad
R(\alpha)=
\begin{pmatrix}
\cos\alpha & -\sin\alpha \\
\sin\alpha & \cos\alpha
\end{pmatrix}.
$$

A rotation is orthogonal, so backward is just its transpose — flip the sign of $\sin$ — with no saved state. Writing $\alpha = \alpha_{p,i}$ and $\delta_{2i}, \delta_{2i+1}$ for the incoming gradient, applying $R(\alpha)^\top$ gives

$$
\mathrm{d}q_{2i}^{(p)} = \cos\alpha\,\delta_{2i} + \sin\alpha\,\delta_{2i+1},
\qquad
\mathrm{d}q_{2i+1}^{(p)} = -\sin\alpha\,\delta_{2i} + \cos\alpha\,\delta_{2i+1}.
$$

K uses the same formula; V is not rotated.

### 5.5 Causal mask and scaled softmax

Within one head, first form unscaled scores and apply the causal mask:

$$
S_{i,j} = q_i^\top k_j,
\qquad
\widetilde{S}_{i,j} =
\begin{cases}
S_{i,j}, & j \le i, \\
-\infty, & j > i .
\end{cases}
$$

With scale $\alpha = 1/\sqrt{d_h}$ and row maximum $m_i = \max_{k \le i} \alpha\widetilde{S}_{i,k}$:

$$
A_{i,j} = \frac{\exp(\alpha\widetilde{S}_{i,j} - m_i)}{\sum_{k \le i}\exp(\alpha\widetilde{S}_{i,k} - m_i)},
\qquad
o_i = \sum_{j \le i} A_{i,j}\,v_j .
$$

The subtraction of $m_i$ is numerically irrelevant (it cancels in the ratio) but prevents overflow. Backward comes in two parts. First through the scaled softmax (future positions get zero gradient):

$$
\mathrm{d}\widetilde{S}_{i,j} =
\begin{cases}
\alpha\,A_{i,j}\left(\mathrm{d}A_{i,j} - \sum_{k \le i} A_{i,k}\,\mathrm{d}A_{i,k}\right), & j \le i,\\
0, & j > i .
\end{cases}
$$

Then through $\widetilde{S} = QK^\top$ and $o = Av$ to Q, K, and V:

$$
\mathrm{d}Q = \mathrm{d}\widetilde{S}\,K,\qquad
\mathrm{d}K = \mathrm{d}\widetilde{S}^\top Q,\qquad
\mathrm{d}V = A^\top\,\mathrm{d}O .
$$

### 5.6 Residual connection

Forward $y = x + f(x)$, so $\partial y/\partial x = I + \partial f/\partial x$. Backward splits at the sum: the gradient entering the sublayer is $\mathrm{d}f = \mathrm{d}y$, and the gradient continuing down the residual stream is the sum of the identity shortcut and the sublayer's input gradient,

$$
\mathrm{d}x = \mathrm{d}y + \mathrm{d}f = \mathrm{d}y + \frac{\partial f}{\partial x}\,\mathrm{d}y .
$$

### 5.7 SwiGLU

Let $\sigma(v) = \frac{1}{1+e^{-v}}$ and $\mathrm{swish}(v) = v\,\sigma(v)$:

$$
h = \mathrm{swish}(g) \odot u,
\qquad
g = s W_{\text{gate}},\quad u = s W_{\text{up}},\quad
r = h W_{\text{down}} .
$$

Backward differentiates the gate and up branches separately:

$$
\mathrm{d}u = \mathrm{d}h \odot \mathrm{swish}(g),
\qquad
\mathrm{d}g = \mathrm{d}h \odot u \odot \Big[\sigma(g) + g\,\sigma(g)\big(1-\sigma(g)\big)\Big],
$$

with $\mathrm{d}h = \mathrm{d}r\,W_{\text{down}}^\top$, followed by $\mathrm{d}s = \mathrm{d}g\,W_{\text{gate}}^\top + \mathrm{d}u\,W_{\text{up}}^\top$.

### 5.8 Tied LM head

Forward, using the same embedding table $E$ and the final normalized activation $a$:

$$
\ell = a E^\top, \qquad \ell \in \mathbb{R}^{N\times V}.
$$

Backward flows both to the activation and back into the shared table:

$$
\mathrm{d}a = \mathrm{d}\ell\,E,
\qquad
\mathrm{d}E_{\text{head}} = \mathrm{d}\ell^\top a .
$$

Because the table is tied, the embedding lookup of Section 5.1 also accumulates into $\mathrm{d}E$; the two contributions are summed.

### 5.9 Cross-entropy (log-sum-exp form)

With target token $t_n$ and row maximum $m_n = \max_{j} \ell_{n,j}$:

$$
L = -\frac{1}{N}\sum_{n=1}^{N}\log \mathrm{softmax}(\ell_n)_{t_n}
  = \frac{1}{N}\sum_{n=1}^{N}\left[m_n + \ln\sum_{j=1}^{V} e^{\ell_{n,j}-m_n} - \ell_{n,t_n}\right].
$$

Subtracting $m_n$ prevents overflow; because $\log\mathrm{softmax}$ never needs the probabilities explicitly, this is both stable and avoids a full $[N,V]$ intermediate buffer. The gradient is the difference between the predicted distribution and the one-hot target:

$$
\mathrm{d}\ell_{n,j} = \frac{1}{N}\Big(\mathrm{softmax}(\ell_n)_j - \mathbf{1}_{j = t_n}\Big).
$$

This is the concrete form of "gradient descent on cross-entropy": push down the score of every wrong token in proportion to its predicted probability, and push up the score of the true token by $1/N$.

### 5.10 Parameter update

After the reverse pass, every parameter $w$ moves against its gradient:

$$
w \leftarrow w - \eta\,\mathrm{d}w .
$$

Clear activations and gradients, take the next window, and repeat. That is the whole model — one step at a time, learning what token should come next.

---

## 6. Reference, differences from the original paper, and disclaimer

### Reference

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems 30 (NeurIPS 2017). <https://arxiv.org/abs/1706.03762>

### Summary: what this document describes vs. the original paper

The model described here is **decoder-only**, while *Attention Is All You Need* introduced an **encoder–decoder** Transformer for sequence-to-sequence tasks such as machine translation. The shared core is the same: residual connections around stacked sublayers, scaled self-attention, a per-position FFN, and end-to-end training by cross-entropy on next-token prediction. The architecture differs in several concrete ways:

| | *Attention Is All You Need* (2017) | Decoder-only model here |
|---|---|---|
| Overall structure | Encoder stack + decoder stack; decoder attends to the encoder output via **cross-attention** | A single stack of decoder-like blocks; no encoder and no cross-attention |
| Self-attention | Encoder is bidirectional; decoder masks future positions | Every self-attention layer is causally masked |
| Objective | Conditional generation of an output sequence given an input sequence | Next-token prediction over one continuous token stream |
| Position encoding | Fixed sinusoidal absolute encodings added to the embeddings | Rotary position embeddings (RoPE) applied to Q and K, encoding relative offsets |
| Normalization | Post-norm LayerNorm (`LayerNorm(x + Sublayer(x))`) | Pre-norm RMSNorm, leaving the residual stream as a clean identity path |
| FFN | Two linear layers with ReLU | SwiGLU gated FFN |
| Embedding / LM head | Separate input and output embedding matrices | Tied embedding table and LM head |

In short, this document is a decoder-only descendant of the 2017 architecture, using the modern recipe that grew out of it, rather than a reproduction of the original encoder–decoder model.

### Disclaimer

These are personal learning notes, written in my own words to build intuition — the keyboard analogy, the residual-stream picture, and the "why does this operator exist" framing are my way of understanding the model, not formal definitions. The equations are simplified to the core operators and omit engineering details such as numerical safeguards, initialization, and optimizer variants. This is not a research paper, a rigorous derivation, or a specification of any particular implementation; for authoritative details, consult the reference above and the source code of the implementation you are using.
