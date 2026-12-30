// ==================== Training flow overview (CPU baseline core) ====================
// The arrow-key menu and process entry point live in main.rs; this module owns
// model construction and the training loop (checkpoint/tokenizer I/O and greedy
// generation are peripheral engineering in peripheral.rs). Core model is a
// dense Transformer (CPU, f32, scalar graph in core_forward.rs / core_backward.rs)
// trained with fixed-lr SGD; no GPU hybrid model, LoPS, or sparse retriever.
//
// Model artifacts live in output/cpuoutput/: each new model retrains its tokenizer
// from the corpus and writes output/cpuoutput/tokenizer.bin; every checkpoint embeds
// that vocab and its FNV-1a fingerprint, so weights stay bound to one tokenizer
// and resume/generation never fall back to rebuilding a vocab from the corpus.
//
// [One full training run]
//   1. Config: Train::default() (blocks=4, hidden_dim=128,
//      head_num=[4,4,4], dff=512, ctx_len=256, batch_size=4, lr=0.01,
//      total_steps=1000, ckpt_every=250, data_set_dir=dataset/), overlaid by
//      config::load from train_config.txt (the menu writes it back after each
//      edit / corpus pick).
//   2. Data: load_corpus reads text -> Tokenizer::build builds the vocab V ->
//      encode produces the token stream -> BatchSampler(tokens, T, B) yields
//      (input, target) batches, both flattened to [B*T].
//   3. Graph build (all params first -> stable IDs): Graph::new(); g.init creates
//      emb:[V,D] (tied with the LM head), per-layer Wq/Wk/Wv/Wo:[D,D],
//      Wgate/Wup:[D,dff], Wdown:[dff,D], plus gamma_attn / gamma_ffn /
//      gamma_final:[D] (set to 1.0 by set_gamma_to_one). Init is U[-0.1,0.1)
//      via splitmix64 hashed by flat index.
//   4. One forward pass, forward():
//        x = Embedding(emb, input)                            [B*T, D]
//        repeat L times:
//          z = RMSNormMul(x, gamma_attn[i])                   fused norm + gamma
//          Q, K, V = z @ Wq, z @ Wk, z @ Wv                   [B*T, D]
//          reshape -> permute -> [B, H, T, d_head]
//          Q, K = RoPE(Q), RoPE(K)
//          scores = Q @ K^T -> causal_mask -> softmax(/sqrt(d_head)) -> ctx = attn @ V
//          permute + reshape -> [B*T, D]
//          x = x + ctx @ Wo                                   residual 1
//          z = RMSNormMul(x, gamma_ffn[i])
//          x = x + Wdown @ (swish(z @ Wgate) * (z @ Wup))     residual 2 (SwiGLU FFN)
//        logits = RMSNormMul(x, gamma_final) @ emb^T          [B*T, V], tied LM head
//        loss = CrossEntropy(logits, target)                  [1]
//   5. One backward / update step:
//        g.backward(loss_id)      -> reverse-order chain rule for dL/dw
//        SGD::step(&mut g)        -> w <- w - lr * dL/dw
//        g.prune_after_step()     -> drop activations, clear Base grads
//        print step / loss.
//   6. Checkpoints: every ckpt_every steps, and at the last step,
//      peripheral::save_checkpoint() writes output/cpuoutput/tokenizer.bin and
//      output/cpuoutput/first.pth (magic MGC2 | vocab fp | vocab | params),
//      binding the vocab to the weights via its fingerprint.
//
// [Notation] d_head = D / H; RMSNorm r = sqrt(mean(x^2) + 1e-4),
//            y = x/r * gamma; softmax fuses scale 1/sqrt(d_head) and masks
//            future positions with -1e9; SwiGLU y = x*sigma(x)*up;
//            loss = -(1/N) * sum log p(target_i | prefix).
use crate::peripheral::{checkpoint_tokenizer, load_checkpoint, save_checkpoint,
    CKPT_PATH, DEFAULT_CORPUS_DIR, TOKENIZER_PATH};
use std::path::PathBuf;
use std::rc::Rc;

use crate::core_backward::SGD;
use crate::core_forward::{Graph, ID};
use crate::tokenizer::{load_corpus, BatchSampler, Tokenizer};

/// Train = training configuration. Holds HYPERPARAMETERS only.
///
/// The weight tensors are NOT stored here -- they are built at model-build
/// time from these knobs (as `Base` nodes in the Graph) and updated by SGD:
///   Wq / Wk / Wv / Wo : [hidden_dim, hidden_dim]  per block (attention)
///   gamma  (rmsnorm)  : [hidden_dim]              per norm (applied via `rms_norm_mul`)
///   Wgate / Wup       : [hidden_dim, dff]         per block (SwiGLU)
///   Wdown             : [dff, hidden_dim]         per block (SwiGLU)
///   embedding         : [vocab_size, hidden_dim]  (tied with the LM head)
pub struct Train {
    // ---- model shape ----
    pub blocks: usize,        // n_layers (L), e.g. 4
    pub hidden_dim: usize,    // D, e.g. 128
    pub head_num: Vec<usize>, // [q_heads, k_heads, v_heads]
    pub dff: usize,           // SwiGLU inner dim, e.g. 512
    pub ctx_len: usize,       // T -- max sequence length, e.g. 256
    pub batch_size: usize,    // B

    // ---- SGD ----
    pub lr: f32,              // fixed learning rate

    pub total_steps: usize,
    /// Save the checkpoint every N steps (and always on the last step).
    pub ckpt_every: usize,

    // ---- data ----
    pub data_set_dir: PathBuf,
}

/// All trainable weights, as Graph node IDs.
///
/// Created ONCE before the training loop, so their IDs stay stable: params are
/// pushed first (indices 0..P-1) and every activation node is appended AFTER
/// them, so `prune_after_step` (which only drops non-Base nodes) never shifts
/// a param index. SGD has no moment state, so no ordinal bookkeeping is needed.
pub(crate) struct Weights {
    emb: ID,           // [V, D]      (tied with the LM head)
    w_q: Vec<ID>,      // [D, D]   per block
    w_k: Vec<ID>,      // [D, D]
    w_v: Vec<ID>,      // [D, D]
    w_o: Vec<ID>,      // [D, D]
    gamma_attn: Vec<ID>, // [D]     per block (pre-attn norm gamma)
    w_gate: Vec<ID>,   // [D, dff] per block
    w_up: Vec<ID>,     // [D, dff]
    w_down: Vec<ID>,   // [dff, D]
    gamma_ffn: Vec<ID>,  // [D]     per block (pre-ffn norm gamma)
    gamma_final: ID,     // [D]     final norm gamma
}

/// rmsnorm gamma should START at 1.0 (not random). core only offers the random
/// `init`, so overwrite the freshly-created node's buffer in place.
fn set_gamma_to_one(g: &mut Graph, id: ID) {
    let data = Rc::make_mut(&mut g.nodes[id].data);
    data.iter_mut().for_each(|x| *x = 1.0);
}

/// One forward pass up to logits:
///   embedding -> L x ( pre-norm+attn+residual , pre-norm+SwiGLU+residual )
///             -> final norm -> tied LM head.
/// Returns the [B*T, V] logits node ID. Split out from `forward` so generation
/// can pick the next token from logits without going through cross-entropy.
///
/// Layout: trunk stays [B*T, D]; only attention enters [B, H, T, d] via two
/// zero-copy reshapes + a permute, then comes back. Standard MHA (q/k/v share
/// the head count `h`); RoPE rotates inside the head dim.
pub(crate) fn forward_logits(
    g: &mut Graph,
    w: &Weights,
    b: usize, t: usize, d: usize, h: usize,
    input: &[usize],
) -> ID {
    let d_head = d / h;
    let n = b * t;

    // token ids [B*T] -> embeddings [B*T, D]
    let mut x = g.embedding(w.emb, input.to_vec());

    for i in 0..w.w_q.len() {
        // ---- pre-attention norm (+ gamma, fused) ----
        let z = g.rms_norm_mul(x, w.gamma_attn[i]);

        // ---- QKV projections : [B*T, D] @ [D, D] -> [B*T, D] ----
        let q = g.mat_mul(z, w.w_q[i]);
        let k = g.mat_mul(z, w.w_k[i]);
        let v = g.mat_mul(z, w.w_v[i]);

        // ---- split heads : [B*T,D] -> [B,T,D] -> [B,T,H,d] -> [B,H,T,d] ----
        let q = g.reshape(q, vec![b, t, d]);
        let k = g.reshape(k, vec![b, t, d]);
        let v = g.reshape(v, vec![b, t, d]);
        let q4 = g.reshape(q, vec![b, t, h, d_head]);
        let k4 = g.reshape(k, vec![b, t, h, d_head]);
        let v4 = g.reshape(v, vec![b, t, h, d_head]);
        let q = g.permute(q4, vec![0, 2, 1, 3]); // [B,H,T,d]
        let k = g.permute(k4, vec![0, 2, 1, 3]);
        let v = g.permute(v4, vec![0, 2, 1, 3]);

        // ---- RoPE on Q,K (rotate within the head dim) ----
        let q = g.rope(q, d_head);
        let k = g.rope(k, d_head);

        // ---- attention : [B,H,T,d] @ [B,H,d,T] -> [B,H,T,T] ----
        let k_t = g.transpose(k);                 // [B,H,d,T]
        let scores = g.mat_mul(q, k_t);           // [B,H,T,T]
        let scores = g.causal_mask(scores);       // mask future positions (op on scores , no extra node)
        let attn = g.softmax(scores, d_head as f32); // /sqrt(d_head) fused into softmax , over last dim
        let ctx = g.mat_mul(attn, v);             // [B,H,T,d]

        // ---- merge heads : [B,H,T,d] -> [B,T,H,d] -> [B,T,D] -> [B*T,D] ----
        let ctx = g.permute(ctx, vec![0, 2, 1, 3]);   // [B,T,H,d]
        let ctx = g.reshape(ctx, vec![b, t, d]);      // [B,T,D]
        let ctx = g.reshape(ctx, vec![n, d]);         // [B*T,D]

        // ---- output projection + residual ----
        let out = g.mat_mul(ctx, w.w_o[i]);
        x = g.add(x, out);

        // ---- pre-FFN norm (+ gamma, fused) ----
        let z = g.rms_norm_mul(x, w.gamma_ffn[i]);

        // ---- SwiGLU : down( swish(gate) * up ) ----
        let gate = g.mat_mul(z, w.w_gate[i]);    // [B*T, dff]
        let up = g.mat_mul(z, w.w_up[i]);        // [B*T, dff]
        let hidden = g.swiglu(gate, up);         // [B*T, dff]
        let out = g.mat_mul(hidden, w.w_down[i]); // [B*T, D]
        x = g.add(x, out);
    }

    // ---- final norm (+ gamma, fused) ----
    let z = g.rms_norm_mul(x, w.gamma_final);

    // ---- tied LM head : [B*T, D] @ [D, V] -> [B*T, V] ----
    let w_head = g.transpose(w.emb);             // [V,D] -> [D,V]
    g.mat_mul(z, w_head)
}

/// Full training forward: logits + fused cross-entropy against `target`.
/// Returns the scalar loss node ID; the caller then does `backward` /
/// `opt.step` / `prune_after_step`.
fn forward(
    g: &mut Graph,
    w: &Weights,
    b: usize, t: usize, d: usize, h: usize,
    input: &[usize],
    target: &[usize],
) -> ID {
    let logits = forward_logits(g, w, b, t, d, h, input);
    g.cross_entropy(logits, target.to_vec())
}

impl Train {
    /// Build all Base params first -> stable node IDs across prune_after_step.
    pub(crate) fn build_model(&self, g: &mut Graph, vocab_size: usize) -> Weights {
        let (d, dff) = (self.hidden_dim, self.dff);
        let mut seed = 1145u32;
        let mut w = Weights {
            emb: g.init(vec![vocab_size, d], seed),
            w_q: Vec::new(), w_k: Vec::new(), w_v: Vec::new(), w_o: Vec::new(),
            gamma_attn: Vec::new(), w_gate: Vec::new(), w_up: Vec::new(),
            w_down: Vec::new(), gamma_ffn: Vec::new(), gamma_final: 0,
        };
        seed += 1;
        for _ in 0..self.blocks {
            w.w_q.push(g.init(vec![d, d], seed)); seed += 1;
            w.w_k.push(g.init(vec![d, d], seed)); seed += 1;
            w.w_v.push(g.init(vec![d, d], seed)); seed += 1;
            w.w_o.push(g.init(vec![d, d], seed)); seed += 1;
            let ga = g.init(vec![d], seed); seed += 1;
            set_gamma_to_one(g, ga);
            w.gamma_attn.push(ga);
            w.w_gate.push(g.init(vec![d, dff], seed)); seed += 1;
            w.w_up.push(g.init(vec![d, dff], seed)); seed += 1;
            w.w_down.push(g.init(vec![dff, d], seed)); seed += 1;
            let gf = g.init(vec![d], seed); seed += 1;
            set_gamma_to_one(g, gf);
            w.gamma_ffn.push(gf);
        }
        w.gamma_final = g.init(vec![d], seed);
        set_gamma_to_one(g, w.gamma_final);
        w
    }

    /// Train from random init (rebuild tokenizer from corpus), or continue from
    /// `resume` using the tokenizer bound inside that checkpoint. Always writes
    /// output/cpuoutput/tokenizer.bin and the final checkpoint together.
    pub fn run(&self, resume: Option<&str>) -> Result<(), String> {
        let (d, b, t) = (self.hidden_dim, self.batch_size, self.ctx_len);
        // standard MHA : q / k / v share the same head count
        let h = self.head_num[0];
        assert!(d % h == 0, "hidden_dim({d}) must be divisible by heads({h})");

        // ---- data and bound tokenizer ----
        println!("loading corpus {:?} ...", self.data_set_dir);
        let text = load_corpus(&self.data_set_dir);
        let (tok, fp) = match resume {
            Some(path) => checkpoint_tokenizer(path)?,
            None => {
                let tok = Tokenizer::build(&text);
                tok.save(TOKENIZER_PATH)?;
                (tok, 0)
            }
        };
        let vocab_size = tok.vocab_size();
        let tokens = tok.encode(&text);
        println!("vocab = {vocab_size} , tokens = {}", tokens.len());
        let mut sampler = BatchSampler::new(tokens, t, b);

        // ---- build model ----
        let mut g = Graph::new();
        let w = self.build_model(&mut g, vocab_size);
        if let Some(path) = resume { load_checkpoint(&mut g, path, fp)?; }

        // ---- optimizer ----
        let mut opt = SGD::new(self.lr);

        // ---- training loop ----
        for step in 0..self.total_steps {
            let (input, target) = sampler.next_batch();
            let loss_id = forward(&mut g, &w, b, t, d, h, &input, &target);
            let loss = g.nodes[loss_id].data[0];
            g.backward(loss_id);
            opt.step(&mut g);
            g.prune_after_step();
            println!("step {:>5}  loss {:>10.4}", step + 1, loss);
            // ---- periodic checkpoint + bound tokenizer ----
            if (step + 1) % self.ckpt_every == 0 || step + 1 == self.total_steps {
                save_checkpoint(&g, &tok, resume.unwrap_or(CKPT_PATH))?;
            }
        }
        Ok(())
    }

}

impl Default for Train {
    fn default() -> Self {
        Train {
            blocks: 4,
            hidden_dim: 128,
            head_num: vec![4, 4, 4],
            dff: 512,
            ctx_len: 256,
            batch_size: 4,
            lr: 0.01,
            total_steps: 1000,
            ckpt_every: 250,
            data_set_dir: PathBuf::from(DEFAULT_CORPUS_DIR),
        }
    }
}

