//! minding CPU baseline console entry point and module wiring root.
//! All modules are declared here; training / weight I/O / generation
//! live in train.rs.
#[path = "core_forward.rs"]
mod core_forward;
#[path = "core_backward.rs"]
mod core_backward;
mod config;
mod peripheral;
mod tokenizer;
mod train;

use std::path::PathBuf;

use dialoguer::{Input, Select};
use crate::peripheral::{list_corpora, CKPT_PATH, DEFAULT_CORPUS_DIR};
use crate::train::Train;

const ITEMS: &[&str] = &[
    "Train from new (rebuild tokenizer in output/cpuoutput)",
    "Train from checkpoint (output/cpuoutput/first.pth)",
    "Modify training params",
    "Reason (greedy generate from output/cpuoutput/first.pth)",
    "Exit",
];

/// Arrow-key field editor: pick one field, type its new value, come back to
/// the list; "<- back" returns to the main menu. Mirrors advance's
/// console.py edit_params, so one parameter can be changed without re-entering
/// every other field. Each successful edit is saved immediately.
fn edit_params(cfg: &mut Train) {
    const FIELDS: [&str; 10] = [
        "blocks", "hidden_dim", "head_num", "dff", "ctx_len",
        "batch_size", "lr", "total_steps", "ckpt_every", "data_set_dir",
    ];
    loop {
        let items: Vec<String> = FIELDS.iter()
            .map(|k| format!("{k} = {}", field_text(cfg, k)))
            .collect();
        let mut menu: Vec<&str> = items.iter().map(|s| s.as_str()).collect();
        menu.push("<- back");
        let idx = match Select::new()
            .with_prompt("modify training params")
            .items(&menu)
            .default(0)
            .interact()
        {
            Ok(i) => i,
            Err(e) => { eprintln!("{e}"); return; }
        };
        if idx == FIELDS.len() {
            return;
        }
        let key = FIELDS[idx];
        let raw: String = match Input::<String>::new()
            .with_prompt(key)
            .default(field_text(cfg, key))
            .interact_text()
        {
            Ok(s) => s,
            Err(e) => { eprintln!("{e}"); continue; }
        };
        let raw = raw.trim();
        match key {
            "lr" => match raw.parse::<f32>() {
                Ok(v) if v > 0.0 => cfg.lr = v,
                _ => { eprintln!("lr expects a positive number"); continue; }
            },
            "head_num" => {
                let heads: Option<Vec<usize>> =
                    raw.split(',').map(|p| p.trim().parse().ok()).collect();
                match heads {
                    Some(v) if v.len() == 3 && v.iter().all(|&n| n > 0) => cfg.head_num = v,
                    _ => { eprintln!("head_num expects three positive ints like 4,4,4"); continue; }
                }
            }
            "data_set_dir" => cfg.data_set_dir = PathBuf::from(raw),
            _ => {
                let v: usize = match raw.parse() {
                    Ok(v) if v > 0 => v,
                    _ => { eprintln!("{key} expects a positive integer"); continue; }
                };
                match key {
                    "blocks" => cfg.blocks = v,
                    "hidden_dim" => cfg.hidden_dim = v,
                    "dff" => cfg.dff = v,
                    "ctx_len" => cfg.ctx_len = v,
                    "batch_size" => cfg.batch_size = v,
                    "total_steps" => cfg.total_steps = v,
                    "ckpt_every" => cfg.ckpt_every = v,
                    _ => {}
                }
            }
        }
        config::save(cfg);
    }
}

/// Current value of `key` as the text shown in the edit menu and used as the
/// dialoguer default.
fn field_text(cfg: &Train, key: &str) -> String {
    match key {
        "blocks" => cfg.blocks.to_string(),
        "hidden_dim" => cfg.hidden_dim.to_string(),
        "head_num" => cfg.head_num.iter().map(|h| h.to_string()).collect::<Vec<_>>().join(","),
        "dff" => cfg.dff.to_string(),
        "ctx_len" => cfg.ctx_len.to_string(),
        "batch_size" => cfg.batch_size.to_string(),
        "lr" => cfg.lr.to_string(),
        "total_steps" => cfg.total_steps.to_string(),
        "ckpt_every" => cfg.ckpt_every.to_string(),
        "data_set_dir" => cfg.data_set_dir.display().to_string(),
        _ => String::new(),
    }
}

/// Resolve cfg.data_set_dir into a corpus file.
///
/// If data_set_dir is already a file, use it. Otherwise treat it as the
/// dataset folder (default `dataset/`), list its `*.txt` files and let the
/// user pick one: the pick is stored in cfg.data_set_dir and None is returned
/// so the caller goes back to the menu, and the next new/resume run uses it.
/// An empty folder prints a hint and returns None. To switch corpus later,
/// set data_set_dir back to the folder via "Modify training params".
fn pick_corpus(cfg: &mut Train) -> Option<PathBuf> {
    if cfg.data_set_dir.is_file() {
        return Some(cfg.data_set_dir.clone());
    }
    let folder = if cfg.data_set_dir.is_dir() {
        cfg.data_set_dir.clone()
    } else {
        PathBuf::from(DEFAULT_CORPUS_DIR)
    };
    let files = list_corpora(&folder);
    if files.is_empty() {
        println!("当前目录未找到可训练的语料，需要是 txt 文档");
        return None;
    }
    let names: Vec<String> = files.iter()
        .map(|f| f.file_name().unwrap_or_default().to_string_lossy().into_owned())
        .collect();
    let idx = match Select::new()
        .with_prompt(format!("select corpus ({})", folder.display()))
        .items(&names)
        .default(0)
        .interact()
    {
        Ok(i) => i,
        Err(e) => { eprintln!("{e}"); return None; }
    };
    cfg.data_set_dir = files[idx].clone();
    config::save(cfg);
    println!("corpus selected: {} (saved; choose new/resume again)", cfg.data_set_dir.display());
    None
}

fn main() {
    let mut cfg = Train::default();
    config::load(&mut cfg);
    loop {
        let pick = Select::new()
            .with_prompt("minding CPU baseline ")
            .items(ITEMS)
            .default(0)
            .interact();
        let sel = match pick {
            Ok(i) => i,
            Err(e) => { eprintln!("menu input failed: {e}"); break; }
        };
        match sel {
            0 | 1 => {
                if pick_corpus(&mut cfg).is_none() { continue; }
                let res = if sel == 0 { cfg.run(None) } else { cfg.run(Some(CKPT_PATH)) };
                if let Err(e) = res { eprintln!("train failed: {e}"); }
            }
            2 => edit_params(&mut cfg),
            3 => {
                let prompt: String = match Input::new()
                    .with_prompt("prompt")
                    .allow_empty(true)
                    .interact_text() { Ok(s) => s, Err(e) => { eprintln!("{e}"); continue; } };
                let max_new: usize = match Input::<usize>::new()
                    .with_prompt("max new chars")
                    .default(60)
                    .interact() { Ok(n) => n, Err(e) => { eprintln!("{e}"); continue; } };
                match cfg.generate(CKPT_PATH, &prompt, max_new) {
                    Ok(text) => println!("\n>>> {text}\n"),
                    Err(e) => eprintln!("generate failed: {e}"),
                }
            }
            _ => break,
        }
    }
}

