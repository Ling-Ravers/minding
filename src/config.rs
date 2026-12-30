//! config.rs -- persists the CPU baseline menu config between sessions.
//!
//! Plain `key=value` text (one per line, `#` comments allowed) so `master`
//! keeps its zero-extra-crate offline build (no serde_json). The menu writes
//! this file after every edit or corpus pick and reads it at startup; an
//! unknown key or unparsable value is reported and skipped, leaving the
//! `Train::default()` value in place, so a hand-edited file can never stop the
//! menu from starting. Delete the file to fall back to the defaults.

use std::fs;
use std::path::PathBuf;

use crate::train::Train;

/// Written by the menu, read at startup; tracked in git with the defaults.
pub const CONFIG_PATH: &str = "train_config.txt";

/// Overlay the persisted values onto `cfg` (defaults stay for anything missing).
pub fn load(cfg: &mut Train) {
    let text = match fs::read_to_string(CONFIG_PATH) {
        Ok(t) => t,
        Err(_) => return, // no file yet -> keep Train::default()
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            eprintln!("config: ignoring line without '=': {line}");
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        let bad = || eprintln!("config: bad value for {key}: {value}");
        match key {
            "blocks" => match value.parse() { Ok(v) => cfg.blocks = v, Err(_) => bad() },
            "hidden_dim" => match value.parse() { Ok(v) => cfg.hidden_dim = v, Err(_) => bad() },
            "head_num" => {
                // [q_heads, k_heads, v_heads], comma separated; must be 3 positive ints
                let heads: Option<Vec<usize>> =
                    value.split(',').map(|s| s.trim().parse().ok()).collect();
                match heads {
                    Some(h) if h.len() == 3 && h.iter().all(|&n| n > 0) => cfg.head_num = h,
                    _ => bad(),
                }
            }
            "dff" => match value.parse() { Ok(v) => cfg.dff = v, Err(_) => bad() },
            "ctx_len" => match value.parse() { Ok(v) => cfg.ctx_len = v, Err(_) => bad() },
            "batch_size" => match value.parse() { Ok(v) => cfg.batch_size = v, Err(_) => bad() },
            "lr" => match value.parse() { Ok(v) => cfg.lr = v, Err(_) => bad() },
            "total_steps" => match value.parse() { Ok(v) => cfg.total_steps = v, Err(_) => bad() },
            "ckpt_every" => match value.parse() {
                Ok(v) if v > 0 => cfg.ckpt_every = v,
                _ => bad(),
            },
            "data_set_dir" => cfg.data_set_dir = PathBuf::from(value),
            _ => {} // forward compatible: ignore keys we do not know
        }
    }
}

/// Rewrite the whole config file from `cfg`.
pub fn save(cfg: &Train) {
    let heads: Vec<String> = cfg.head_num.iter().map(|h| h.to_string()).collect();
    let text = format!(
        "# minding CPU baseline config -- written by the menu, read at startup.\n\
         # Delete this file to fall back to Train::default().\n\
         blocks={}\n\
         hidden_dim={}\n\
         head_num={}\n\
         dff={}\n\
         ctx_len={}\n\
         batch_size={}\n\
         lr={}\n\
         total_steps={}\n\
         ckpt_every={}\n\
         data_set_dir={}\n",
        cfg.blocks,
        cfg.hidden_dim,
        heads.join(","),
        cfg.dff,
        cfg.ctx_len,
        cfg.batch_size,
        cfg.lr,
        cfg.total_steps,
        cfg.ckpt_every,
        cfg.data_set_dir.display(),
    );
    if let Err(e) = fs::write(CONFIG_PATH, text) {
        eprintln!("config: cannot write {CONFIG_PATH}: {e}");
    }
}
