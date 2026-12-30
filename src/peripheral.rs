//! peripheral.rs -- peripheral engineering outside the core training loop.
//! Owns checkpoint/tokenizer serialization, fingerprint validation, and greedy
//! generation from a saved model. Kept separate from train.rs so the core
//! training math (forward / backward / SGD) stays untouched by I/O and inference.

use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::core_forward::{Graph, Operation};
use crate::tokenizer::Tokenizer;
use crate::train::{forward_logits, Train};

/// Per-model output directory and checkpoint/tokenizer filenames.
pub const CPU_OUTPUT_DIR: &str = "output/cpuoutput";
pub const CKPT_PATH: &str = "output/cpuoutput/first.pth";
pub const TOKENIZER_PATH: &str = "output/cpuoutput/tokenizer.bin";
/// Default corpus folder. `dataset/` holds raw `.txt` files only; everything
/// generated (tokenizer.bin, checkpoints) goes to CPU_OUTPUT_DIR.
pub const DEFAULT_CORPUS_DIR: &str = "dataset";
/// Magic for a bound checkpoint: "MGC2" | u64 fp | [MGV1 vocab] | u32 count | params.
const CKPT_MAGIC: &[u8; 4] = b"MGC2";

/// List the `*.txt` corpus files directly under `folder`, sorted by name so the
/// menu order (and therefore the default pick) is deterministic.
pub fn list_corpora(folder: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = match fs::read_dir(folder) {
        Ok(rd) => rd.filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "txt"))
            .collect(),
        Err(_) => Vec::new(),
    };
    files.sort();
    files
}

/// Read one little-endian u32 from `buf`, advancing `pos`.
fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32, String> {
    let b = buf.get(*pos..*pos + 4).ok_or_else(|| "truncated u32".to_string())?;
    *pos += 4;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Read one little-endian u64 from `buf`, advancing `pos`.
fn read_u64(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let b = buf.get(*pos..*pos + 8).ok_or_else(|| "truncated u64".to_string())?;
    *pos += 8;
    Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
}

/// Parse the checkpoint header and verify the embedded vocab against its fp.
/// Returns (bound tokenizer, fingerprint, byte offset of the param section).
fn parse_ckpt_header(buf: &[u8]) -> Result<(Tokenizer, u64, usize), String> {
    if buf.len() < 4 || &buf[..4] != CKPT_MAGIC {
        return Err("not a master v2 checkpoint (expected MGC2)".to_string());
    }
    let mut pos = 4;
    let fp = read_u64(buf, &mut pos)?;
    let (tok, used) = Tokenizer::parse(&buf[pos..])?;
    pos += used;
    if tok.fingerprint() != fp {
        return Err(format!("checkpoint vocab fingerprint mismatch: header {fp:016x}, vocab {:016x}",
            tok.fingerprint()));
    }
    Ok((tok, fp, pos))
}

/// Read the tokenizer bound to a checkpoint and verify output/cpuoutput/tokenizer.bin
/// agrees with it. Resume and generation use this vocab, never a corpus rebuild.
pub fn checkpoint_tokenizer(path: &str) -> Result<(Tokenizer, u64), String> {
    let buf = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let (tok, fp, _) = parse_ckpt_header(&buf)?;
    let disk = Tokenizer::load(TOKENIZER_PATH)
        .map_err(|e| format!("bound tokenizer {TOKENIZER_PATH}: {e}"))?;
    if disk.fingerprint() != fp {
        return Err(format!("{TOKENIZER_PATH} (fp {:016x}) does not match {path} (fp {:016x})",
            disk.fingerprint(), fp));
    }
    println!("using bound tokenizer {TOKENIZER_PATH} (V={}, fp={fp:016x})", tok.vocab_size());
    Ok((tok, fp))
}

/// Save a checkpoint with its bound tokenizer to output/cpuoutput/tokenizer.bin and
/// all Base params in graph-ID order to `path`:
///   "MGC2" | u64 fp | [MGV1 vocab] | u32 count | per param: rank, dims, f32 data
pub fn save_checkpoint(g: &Graph, tok: &Tokenizer, path: &str) -> Result<(), String> {
    fs::create_dir_all(CPU_OUTPUT_DIR)
        .map_err(|e| format!("create dir {CPU_OUTPUT_DIR}: {e}"))?;
    tok.save(TOKENIZER_PATH)?;
    let fp = tok.fingerprint();
    let params: Vec<_> = g.nodes.iter()
        .filter(|n| matches!(n.operation, Operation::Base))
        .collect();
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(CKPT_MAGIC);
    buf.extend_from_slice(&fp.to_le_bytes());
    buf.extend_from_slice(&tok.serialize());
    buf.extend_from_slice(&(params.len() as u32).to_le_bytes());
    for p in &params {
        buf.extend_from_slice(&(p.schema.len() as u32).to_le_bytes());
        for &dim in p.schema.iter() {
            buf.extend_from_slice(&(dim as u32).to_le_bytes());
        }
        for x in p.data.iter() {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    fs::write(path, buf).map_err(|e| format!("write {path}: {e}"))?;
    println!("saved {} param tensors + bound tokenizer (V={}) -> {path}",
        params.len(), tok.vocab_size());
    Ok(())
}

/// Load Base params from a bound checkpoint, verifying its fingerprint matches
/// the tokenizer already used to build `g`. Base node order must be unchanged.
pub fn load_checkpoint(g: &mut Graph, path: &str, expected_fp: u64) -> Result<(), String> {
    let buf = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let (_, fp, mut pos) = parse_ckpt_header(&buf)?;
    if fp != expected_fp {
        return Err(format!("checkpoint vocab fp {fp:016x} != expected {expected_fp:016x}"));
    }
    let count = read_u32(&buf, &mut pos)? as usize;
    // collect IDs first: g.nodes is mutated below when overwriting param data
    let mut ids = g.nodes.iter().enumerate()
        .filter(|(_, n)| matches!(n.operation, Operation::Base))
        .map(|(i, _)| i).collect::<Vec<_>>().into_iter();
    for _ in 0..count {
        let rank = read_u32(&buf, &mut pos)? as usize;
        let mut schema = Vec::with_capacity(rank);
        for _ in 0..rank { schema.push(read_u32(&buf, &mut pos)? as usize); }
        let nelems: usize = schema.iter().product();
        let bytes = nelems * 4;
        let slice = buf.get(pos..pos + bytes).ok_or_else(|| "truncated tensor data".to_string())?;
        pos += bytes;
        let id = ids.next().ok_or_else(|| "checkpoint has more tensors than the graph".to_string())?;
        if *g.nodes[id].schema != schema {
            return Err(format!("param #{id}: ckpt schema {schema:?} != graph {:?}", g.nodes[id].schema));
        }
        let data = Rc::make_mut(&mut g.nodes[id].data);
        for (dst, chunk) in data.iter_mut().zip(slice.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }
    if ids.next().is_some() {
        return Err("checkpoint has fewer tensors than the graph".to_string());
    }
    println!("loaded {} param tensors <- {path}", count);
    Ok(())
}

impl Train {
    /// Greedy autoregressive generation from a bound checkpoint.
    /// Uses only the checkpoint's tokenizer (no corpus rebuild), so generation
    /// stays consistent with the weights. No KV cache: every new token rebuilds
    /// the prefix graph, then prune_after_step drops activations.
    pub fn generate(&self, ckpt: &str, prompt: &str, max_new: usize) -> Result<String, String> {
        let (d, h) = (self.hidden_dim, self.head_num[0]);
        assert!(d % h == 0, "hidden_dim({d}) must be divisible by heads({h})");
        let (tok, fp) = checkpoint_tokenizer(ckpt)?;
        let vocab_size = tok.vocab_size();
        let mut ids = tok.encode(prompt);
        if ids.is_empty() { return Err("prompt has no chars in bound tokenizer".to_string()); }

        let mut g = Graph::new();
        let w = self.build_model(&mut g, vocab_size);
        load_checkpoint(&mut g, ckpt, fp)?;

        for _ in 0..max_new {
            let start = ids.len().saturating_sub(self.ctx_len);
            let input = &ids[start..];
            let t = input.len();
            let logits_id = forward_logits(&mut g, &w, 1, t, d, h, input);
            let row = &g.nodes[logits_id].data[(t - 1) * vocab_size..t * vocab_size];
            let next = row.iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i).unwrap_or(0);
            g.prune_after_step();
            ids.push(next);
        }
        Ok(tok.decode(&ids))
    }
}

