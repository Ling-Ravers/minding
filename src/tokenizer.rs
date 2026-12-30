//! tokenizer module : char-level tokenizer + corpus loading + batch sampling.
//! only `std`, zero external deps.
//!
//! pipeline :  corpus(text) --load_corpus--> text --Tokenizer::build--> vocab
//!             text --encode--> ids --BatchSampler--> (input,target) batches

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

/// Magic for a standalone tokenizer snapshot: "MGV1" | u32 V | V * u32 codepoint.
const VOCAB_MAGIC: &[u8; 4] = b"MGV1";

// ------------------------------------------------------------------ tokenizer

/// char-level tokenizer.
///
/// vocab = the unique chars of the corpus, kept **sorted** so id assignment is
/// deterministic (same corpus -> same vocab, no HashMap-order randomness).
pub struct Tokenizer {
    char_to_id: HashMap<char, usize>, // encode : char -> id
    id_to_char: Vec<char>,            // sorted vocab chars ; len == vocab_size
}

impl Tokenizer {
    /// scan `text`, collect its unique chars (sorted), assign ids 0..V-1.
    pub fn build(text: &str) -> Self {
        let uniq: BTreeSet<char> = text.chars().collect();
        let id_to_char: Vec<char> = uniq.into_iter().collect();
        let mut char_to_id = HashMap::with_capacity(id_to_char.len());
        for (id, &c) in id_to_char.iter().enumerate() {
            char_to_id.insert(c, id);
        }
        Tokenizer { char_to_id, id_to_char }
    }

    /// text -> ids. chars outside the vocab are skipped (can't happen when
    /// encoding the corpus itself, since the vocab is built from it).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|c| self.char_to_id.get(&c).copied())
            .collect()
    }

    /// ids -> text (inverse of encode), used by the reason menu to print samples.
    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&id| self.id_to_char[id]).collect()
    }

    /// vocab size V.
    pub fn vocab_size(&self) -> usize {
        self.id_to_char.len()
    }

    /// Deterministic FNV-1a 64-bit fingerprint over the ordered vocab.
    /// Checkpoints store this to bind weights to the exact tokenizer they were
    /// trained with: a different corpus -> different vocab -> different fp.
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &c in &self.id_to_char {
            for b in (c as u32).to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
        }
        h
    }

    /// Serialize as "MGV1" | u32 V | V * u32 codepoint (fixed-width, portable).
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(8 + self.id_to_char.len() * 4);
        buf.extend_from_slice(VOCAB_MAGIC);
        buf.extend_from_slice(&(self.id_to_char.len() as u32).to_le_bytes());
        for &c in &self.id_to_char {
            buf.extend_from_slice(&(c as u32).to_le_bytes());
        }
        buf
    }

    /// Write the standalone tokenizer snapshot; creates parent dirs on demand.
    pub fn save(&self, path: &str) -> Result<(), String> {
        if let Some(dir) = Path::new(path).parent() {
            if !dir.as_os_str().is_empty() {
                fs::create_dir_all(dir).map_err(|e| format!("create dir {:?}: {e}", dir))?;
            }
        }
        fs::write(path, self.serialize()).map_err(|e| format!("write {path}: {e}"))
    }

    /// Load a standalone tokenizer snapshot written by `save`.
    pub fn load(path: &str) -> Result<Self, String> {
        let buf = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_bytes(&buf)
    }

    /// Parse vocab bytes from a standalone file or an embedded checkpoint header.
    /// Returns (tokenizer, bytes_consumed) so a checkpoint can read what follows.
    pub fn parse(buf: &[u8]) -> Result<(Self, usize), String> {
        if buf.len() < 8 || &buf[..4] != VOCAB_MAGIC {
            return Err("bad tokenizer magic (expected MGV1)".to_string());
        }
        let v = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
        let used = 8 + v * 4;
        let cps_buf = buf.get(8..used).ok_or_else(|| "truncated tokenizer vocab".to_string())?;
        let mut id_to_char = Vec::with_capacity(v);
        for chunk in cps_buf.chunks_exact(4) {
            let cp = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let c = char::from_u32(cp).ok_or_else(|| format!("invalid unicode codepoint {cp}"))?;
            id_to_char.push(c);
        }
        let mut char_to_id = HashMap::with_capacity(v);
        for (id, &c) in id_to_char.iter().enumerate() {
            if char_to_id.insert(c, id).is_some() {
                return Err("duplicate char in saved vocab".to_string());
            }
        }
        Ok((Tokenizer { char_to_id, id_to_char }, used))
    }

    /// Parse a complete standalone vocab buffer.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        Self::parse(buf).map(|(t, _)| t)
    }
}

// ------------------------------------------------------------------ corpus

/// read the corpus into one big string.
/// `path` may be a single file, or a directory (all its files, sorted, concatenated).
pub fn load_corpus(path: &Path) -> String {
    if path.is_file() {
        return fs::read_to_string(path).unwrap_or_else(|e| panic!("read {:?}: {}", path, e));
    }
    let mut paths: Vec<_> = fs::read_dir(path)
        .unwrap_or_else(|e| panic!("read dir {:?}: {}", path, e))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    paths.sort(); // deterministic order
    let mut text = String::new();
    for p in paths {
        text.push_str(&fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {:?}: {}", p, e)));
    }
    text
}

// ------------------------------------------------------------------ batching

/// yields (input, target) batches for next-token training.
///
///   input  = tokens[start .. start+T]
///   target = tokens[start+1 .. start+T+1]   (input shifted left by one)
///
/// both are flattened to length B*T -- the `[B*T, D]` trunk layout the model uses.
pub struct BatchSampler {
    tokens: Vec<usize>,
    ctx_len: usize,
    batch_size: usize,
    rng: u64, // xorshift64 state, fixed seed -> reproducible batches
}

impl BatchSampler {
    pub fn new(tokens: Vec<usize>, ctx_len: usize, batch_size: usize) -> Self {
        assert!(tokens.len() > ctx_len, "corpus too short for ctx_len={ctx_len}");
        BatchSampler { tokens, ctx_len, batch_size, rng: 0x9E37_79B9_7F4A_7C15 }
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        x
    }

    /// one batch : `batch_size` windows of `ctx_len` tokens at random starts.
    pub fn next_batch(&mut self) -> (Vec<usize>, Vec<usize>) {
        // need start+ctx_len+1 <= len  =>  start in 0..len-ctx_len
        let n_starts = self.tokens.len() - self.ctx_len; // >= 1 (checked in new)
        let mut inputs = Vec::with_capacity(self.batch_size * self.ctx_len);
        let mut targets = Vec::with_capacity(self.batch_size * self.ctx_len);
        for _ in 0..self.batch_size {
            let start = (self.next_rand() % n_starts as u64) as usize;
            inputs.extend_from_slice(&self.tokens[start..start + self.ctx_len]);
            targets.extend_from_slice(&self.tokens[start + 1..start + self.ctx_len + 1]);
        }
        (inputs, targets)
    }
}

// ------------------------------------------------------------------ tests
