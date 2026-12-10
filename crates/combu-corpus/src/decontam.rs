//! Zero-contamination benchmark n-gram & exact-string index with O(L) document scanning.
//!
//! Supports loading evaluation suites from:
//! - `.txt` (1 item per line)
//! - `.tsv` (e.g. Combu IME suites `reading\tgold_alts[\tleft_context]`)
//! - `.jsonl` / `.ndjson` (extracts `text`, `question`, `prompt`, `input`, `expected_output`, `answer`)
//! - `.json` (AJIMEE-Bench `evaluation_items.json` with `expected_output` & `context_text`)

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use crate::io::{extract_all_json_strings_for_key, extract_json_string_field};
use crate::normalize::canonical_for_match;
use crate::sha256::{hash64, mix64};

const RK_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

/// N-gram + exact-string benchmark decontamination index with O(1)-per-char rolling Rabin-Karp hash.
#[derive(Clone, Debug)]
pub struct DecontamIndex {
    ngram_len: usize,
    rk_base_pow: u64,
    ngram_hashes: HashSet<u64>,
    exact_hashes: HashSet<u64>,
    items_loaded: usize,
}

impl DecontamIndex {
    pub fn new(ngram_len: usize) -> Self {
        let n = ngram_len.max(4);
        Self {
            ngram_len: n,
            rk_base_pow: RK_BASE.wrapping_pow(n as u32),
            ngram_hashes: HashSet::new(),
            exact_hashes: HashSet::new(),
            items_loaded: 0,
        }
    }

    pub fn ngram_len(&self) -> usize {
        self.ngram_len
    }

    pub fn ngram_count(&self) -> usize {
        self.ngram_hashes.len()
    }

    pub fn exact_count(&self) -> usize {
        self.exact_hashes.len()
    }

    pub fn items_loaded(&self) -> usize {
        self.items_loaded
    }

    pub fn is_empty(&self) -> bool {
        self.ngram_hashes.is_empty() && self.exact_hashes.is_empty()
    }

    /// Add one raw evaluation string to the index.
    pub fn add_text(&mut self, raw: &str) {
        let canon = canonical_for_match(raw);
        let chars: Vec<char> = canon.chars().collect();
        if chars.len() < 4 {
            return;
        }
        self.items_loaded += 1;
        self.exact_hashes.insert(hash64(canon.as_bytes()));

        if chars.len() >= self.ngram_len {
            let n = self.ngram_len;
            let mut h: u64 = 0;
            for &c in &chars[..n] {
                h = h
                    .wrapping_mul(RK_BASE)
                    .wrapping_add(u64::from(c as u32) + 1);
            }
            self.ngram_hashes.insert(mix64(h));
            for i in n..chars.len() {
                let c_out = u64::from(chars[i - n] as u32) + 1;
                let c_in = u64::from(chars[i] as u32) + 1;
                h = h
                    .wrapping_mul(RK_BASE)
                    .wrapping_add(c_in)
                    .wrapping_sub(c_out.wrapping_mul(self.rk_base_pow));
                self.ngram_hashes.insert(mix64(h));
            }
        }
    }

    /// Load benchmark items from a file (`.txt`, `.tsv`, `.jsonl`, `.json`).
    pub fn load_file(&mut self, path: &Path) -> io::Result<usize> {
        let before = self.items_loaded;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        match ext.as_str() {
            "json" => self.load_json_file(path)?,
            "jsonl" | "ndjson" => self.load_jsonl_file(path)?,
            "tsv" => self.load_tsv_file(path)?,
            _ => self.load_txt_file(path)?,
        }
        Ok(self.items_loaded - before)
    }

    fn load_txt_file(&mut self, path: &Path) -> io::Result<()> {
        let reader = BufReader::new(File::open(path)?);
        for line in reader.lines() {
            let l = line?;
            let t = l.trim();
            if !t.is_empty() {
                self.add_text(t);
            }
        }
        Ok(())
    }

    /// Parses Combu IME TSV suites: `reading<TAB>gold_pipe_alts[<TAB>left_context]`.
    fn load_tsv_file(&mut self, path: &Path) -> io::Result<()> {
        let reader = BufReader::new(File::open(path)?);
        for line in reader.lines() {
            let l = line?;
            let t = l.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = t.split('\t').collect();
            if cols.len() >= 2 {
                let left_ctx = cols.get(2).copied().unwrap_or("").trim();
                for alt in cols[1].split('|') {
                    let g = alt.trim();
                    if !g.is_empty() {
                        self.add_text(g);
                        if !left_ctx.is_empty() {
                            self.add_text(&format!("{left_ctx}{g}"));
                        }
                    }
                }
            } else {
                self.add_text(t);
            }
        }
        Ok(())
    }

    fn load_jsonl_file(&mut self, path: &Path) -> io::Result<()> {
        const KEYS: &[&str] = &[
            "\"text\"",
            "\"question\"",
            "\"prompt\"",
            "\"input\"",
            "\"expected_output\"",
            "\"answer\"",
            "\"context_text\"",
            "\"ex\"",
        ];
        let reader = BufReader::new(File::open(path)?);
        for line in reader.lines() {
            let l = line?;
            for key in KEYS {
                if let Some(val) = extract_json_string_field(&l, key) {
                    self.add_text(&val);
                }
            }
        }
        Ok(())
    }

    /// Loads AJIMEE-Bench `evaluation_items.json` or generic JSON benchmark files.
    fn load_json_file(&mut self, path: &Path) -> io::Result<()> {
        let content = std::fs::read_to_string(path)?;
        let expected = extract_all_json_strings_for_key(&content, "\"expected_output\"");
        let contexts = extract_all_json_strings_for_key(&content, "\"context_text\"");
        let questions = extract_all_json_strings_for_key(&content, "\"question\"");
        let prompts = extract_all_json_strings_for_key(&content, "\"prompt\"");
        let texts = extract_all_json_strings_for_key(&content, "\"text\"");

        for s in &expected {
            self.add_text(s);
        }
        for s in &contexts {
            self.add_text(s);
        }
        // Pair context_text + expected_output when counts align (e.g. AJIMEE-Bench v2)
        if !contexts.is_empty() && contexts.len() == expected.len() {
            for (ctx, exp) in contexts.iter().zip(expected.iter()) {
                let tail: String = ctx
                    .chars()
                    .rev()
                    .take(16)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                if !tail.is_empty() {
                    self.add_text(&format!("{tail}{exp}"));
                }
            }
        }
        for s in questions.iter().chain(prompts.iter()).chain(texts.iter()) {
            self.add_text(s);
        }
        Ok(())
    }

    /// Check in O(L) whether `text` matches any indexed exact string or N-gram.
    pub fn is_contaminated(&self, text: &str) -> bool {
        if self.is_empty() {
            return false;
        }
        let canon = canonical_for_match(text);
        if self.exact_hashes.contains(&hash64(canon.as_bytes())) {
            return true;
        }
        if self.ngram_hashes.is_empty() {
            return false;
        }
        let chars: Vec<char> = canon.chars().collect();
        let n = self.ngram_len;
        if chars.len() < n {
            return false;
        }
        let mut h: u64 = 0;
        for &c in &chars[..n] {
            h = h
                .wrapping_mul(RK_BASE)
                .wrapping_add(u64::from(c as u32) + 1);
        }
        if self.ngram_hashes.contains(&mix64(h)) {
            return true;
        }
        for i in n..chars.len() {
            let c_out = u64::from(chars[i - n] as u32) + 1;
            let c_in = u64::from(chars[i] as u32) + 1;
            h = h
                .wrapping_mul(RK_BASE)
                .wrapping_add(c_in)
                .wrapping_sub(c_out.wrapping_mul(self.rk_base_pow));
            if self.ngram_hashes.contains(&mix64(h)) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_exact_and_ngram_leakage() {
        let mut idx = DecontamIndex::new(8);
        idx.add_text("富士山の標高は3776メートルである。");
        assert!(idx.is_contaminated(
            "日本の最高峰である富士山の標高は3776メートルである。知っていますか？"
        ));
        assert!(!idx.is_contaminated("東京タワーは東京都港区にある電波塔です。"));
    }
}
