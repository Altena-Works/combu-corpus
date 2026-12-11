//! Zero-contamination benchmark n-gram & exact-string index with O(L) document scanning.
//!
//! Supports loading evaluation suites from:
//! - `.txt` (1 item per line)
//! - `.tsv` (tab-separated evaluation suites `key\tgold_alts[\tleft_context]`)
//! - `.jsonl` / `.ndjson` (extracts `text`, `question`, `prompt`, `input`, `expected_output`, `answer`)
//! - `.json` (AJIMEE-Bench `evaluation_items.json` with `expected_output` & `context_text`)

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use crate::io::{extract_all_json_strings_for_key, extract_json_string_field};
use crate::normalize::canonical_for_match;
use crate::sha256::{hash64, FastBuildHasher};

const RK_BASE: u64 = 0x9E37_79B9_7F4A_7C15;
const L1_BLOOM_WORDS: usize = 4096; // 32 KiB L1D-resident 2-hash bitset (262,144 bits)
const L1_BLOOM_MASK: usize = L1_BLOOM_WORDS - 1;
const L2_BLOOM_WORDS: usize = 32768; // 256 KiB L2-resident 2-hash bitset (2,097,152 bits)
const L2_BLOOM_MASK: usize = L2_BLOOM_WORDS - 1;
const TAIL2_WORDS: usize = 1024; // 8 KiB L1D-resident 2-byte ASCII suffix filter (65,536 bits)

#[inline(always)]
fn fast_mix(h: u64) -> u64 {
    // Bijective single-shift avalanche over RK_BASE polynomial hash (zero extra multiplies).
    h ^ (h >> 33)
}

fn boxed_zero_array<const N: usize>() -> Box<[u64; N]> {
    vec![0u64; N]
        .into_boxed_slice()
        .try_into()
        .expect("exact boxed array length")
}

/// N-gram + exact-string benchmark decontamination index with O(1)-per-char rolling Rabin-Karp hash,
/// 8 KiB 2-byte ASCII suffix pre-filter (for compact suites), and adaptive L1/L2-resident 2-hash
/// Bloom pre-filter (0 false negatives, exact verification via hash set).
#[derive(Clone, Debug)]
pub struct DecontamIndex {
    ngram_len: usize,
    rk_base_pow: u64,
    ascii_out_lut: [u64; 256],
    ascii_tail2_bits: Box<[u64; TAIL2_WORDS]>,
    bloom_l1: Box<[u64; L1_BLOOM_WORDS]>,
    bloom_l2: Box<[u64; L2_BLOOM_WORDS]>,
    ngram_hashes: HashSet<u64, FastBuildHasher>,
    exact_hashes: HashSet<u64, FastBuildHasher>,
    items_loaded: usize,
}

impl DecontamIndex {
    pub fn new(ngram_len: usize) -> Self {
        let n = ngram_len.max(4);
        let rk_base_pow = RK_BASE.wrapping_pow(n as u32);
        let mut ascii_out_lut = [0u64; 256];
        for (b, slot) in ascii_out_lut.iter_mut().enumerate() {
            *slot = (b as u64 + 1).wrapping_mul(rk_base_pow);
        }
        Self {
            ngram_len: n,
            rk_base_pow,
            ascii_out_lut,
            ascii_tail2_bits: boxed_zero_array::<TAIL2_WORDS>(),
            bloom_l1: boxed_zero_array::<L1_BLOOM_WORDS>(),
            bloom_l2: boxed_zero_array::<L2_BLOOM_WORDS>(),
            ngram_hashes: HashSet::with_hasher(FastBuildHasher::default()),
            exact_hashes: HashSet::with_hasher(FastBuildHasher::default()),
            items_loaded: 0,
        }
    }

    #[inline]
    fn insert_ngram(&mut self, mh: u64) {
        let mh2 = mh.rotate_right(32);
        self.bloom_l1[((mh >> 6) as usize) & L1_BLOOM_MASK] |= 1u64 << (mh & 63);
        self.bloom_l1[((mh2 >> 6) as usize) & L1_BLOOM_MASK] |= 1u64 << (mh2 & 63);
        self.bloom_l2[((mh >> 6) as usize) & L2_BLOOM_MASK] |= 1u64 << (mh & 63);
        self.bloom_l2[((mh2 >> 6) as usize) & L2_BLOOM_MASK] |= 1u64 << (mh2 & 63);
        self.ngram_hashes.insert(mh);
    }

    #[inline(always)]
    fn contains_ngram_l1(&self, mh: u64) -> bool {
        if (self.bloom_l1[((mh >> 6) as usize) & L1_BLOOM_MASK] & (1u64 << (mh & 63))) == 0 {
            return false;
        }
        let mh2 = mh.rotate_right(32);
        if (self.bloom_l1[((mh2 >> 6) as usize) & L1_BLOOM_MASK] & (1u64 << (mh2 & 63))) == 0 {
            return false;
        }
        self.ngram_hashes.contains(&mh)
    }

    #[inline(always)]
    fn contains_ngram_l2(&self, mh: u64) -> bool {
        if (self.bloom_l2[((mh >> 6) as usize) & L2_BLOOM_MASK] & (1u64 << (mh & 63))) == 0 {
            return false;
        }
        let mh2 = mh.rotate_right(32);
        if (self.bloom_l2[((mh2 >> 6) as usize) & L2_BLOOM_MASK] & (1u64 << (mh2 & 63))) == 0 {
            return false;
        }
        self.ngram_hashes.contains(&mh)
    }

    #[inline(always)]
    fn record_ascii_tail2(&mut self, c_prev: char, c_last: char) {
        if c_prev.is_ascii() && c_last.is_ascii() {
            let pair = ((c_prev as usize) << 8) | (c_last as usize);
            self.ascii_tail2_bits[pair >> 6] |= 1u64 << (pair & 63);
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
            self.insert_ngram(fast_mix(h));
            self.record_ascii_tail2(chars[n - 2], chars[n - 1]);
            for i in n..chars.len() {
                let c_out = u64::from(chars[i - n] as u32) + 1;
                let c_in = u64::from(chars[i] as u32) + 1;
                h = h
                    .wrapping_mul(RK_BASE)
                    .wrapping_add(c_in)
                    .wrapping_sub(c_out.wrapping_mul(self.rk_base_pow));
                self.insert_ngram(fast_mix(h));
                self.record_ascii_tail2(chars[i - 1], chars[i]);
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

    /// Parses tab-separated evaluation suites: `key<TAB>gold_pipe_alts[<TAB>left_context]`.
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
        self.is_contaminated_canonical(&canon)
    }

    /// Check in O(L) whether an already-canonicalized string matches any indexed exact string or N-gram.
    pub fn is_contaminated_canonical(&self, canon: &str) -> bool {
        if self.is_empty() {
            return false;
        }
        if self.exact_hashes.contains(&hash64(canon.as_bytes())) {
            return true;
        }
        if self.ngram_hashes.is_empty() {
            return false;
        }
        let n = self.ngram_len;
        let use_l1 = self.ngram_hashes.len() <= 4096;
        if canon.is_ascii() {
            let bytes = canon.as_bytes();
            if bytes.len() < n {
                return false;
            }
            // Compact suites (<= 2,048 N-grams): L1D-resident 8 KiB 2-byte ASCII suffix filter
            // skips >97% of positions without touching rolling hash multiplies or Bloom probes.
            if self.ngram_hashes.len() <= 2048 {
                let tail2 = &*self.ascii_tail2_bits;
                let mut i = n - 1;
                let blen = bytes.len();
                while i < blen {
                    let pair = ((bytes[i - 1] as usize) << 8) | (bytes[i] as usize);
                    if (tail2[pair >> 6] & (1u64 << (pair & 63))) != 0 {
                        let mut h: u64 = 0;
                        for &b in &bytes[i + 1 - n..=i] {
                            h = h.wrapping_mul(RK_BASE).wrapping_add(u64::from(b) + 1);
                        }
                        if self.contains_ngram_l1(fast_mix(h)) {
                            return true;
                        }
                    }
                    i += 1;
                }
                return false;
            }
            let out_lut = &self.ascii_out_lut;
            let mut h: u64 = 0;
            for &b in &bytes[..n] {
                h = h.wrapping_mul(RK_BASE).wrapping_add(u64::from(b) + 1);
            }
            if use_l1 {
                if self.contains_ngram_l1(fast_mix(h)) {
                    return true;
                }
                for i in n..bytes.len() {
                    let c_in = u64::from(bytes[i]) + 1;
                    h = h
                        .wrapping_mul(RK_BASE)
                        .wrapping_add(c_in)
                        .wrapping_sub(out_lut[bytes[i - n] as usize]);
                    if self.contains_ngram_l1(fast_mix(h)) {
                        return true;
                    }
                }
            } else {
                if self.contains_ngram_l2(fast_mix(h)) {
                    return true;
                }
                for i in n..bytes.len() {
                    let c_in = u64::from(bytes[i]) + 1;
                    h = h
                        .wrapping_mul(RK_BASE)
                        .wrapping_add(c_in)
                        .wrapping_sub(out_lut[bytes[i - n] as usize]);
                    if self.contains_ngram_l2(fast_mix(h)) {
                        return true;
                    }
                }
            }
            return false;
        }

        // Zero-allocation stack ring buffer for arbitrary Unicode N-grams (fallback to Vec if n > 64).
        if n <= 64 {
            let mut ring = [0u32; 64];
            let mut count = 0usize;
            let mut h: u64 = 0;
            for ch in canon.chars() {
                let c_val = ch as u32;
                let slot = count % n;
                if count < n {
                    ring[slot] = c_val;
                    h = h.wrapping_mul(RK_BASE).wrapping_add(u64::from(c_val) + 1);
                    count += 1;
                    if count == n {
                        let mh = fast_mix(h);
                        if (use_l1 && self.contains_ngram_l1(mh))
                            || (!use_l1 && self.contains_ngram_l2(mh))
                        {
                            return true;
                        }
                    }
                } else {
                    let c_out = u64::from(ring[slot]) + 1;
                    ring[slot] = c_val;
                    h = h
                        .wrapping_mul(RK_BASE)
                        .wrapping_add(u64::from(c_val) + 1)
                        .wrapping_sub(c_out.wrapping_mul(self.rk_base_pow));
                    count += 1;
                    let mh = fast_mix(h);
                    if (use_l1 && self.contains_ngram_l1(mh))
                        || (!use_l1 && self.contains_ngram_l2(mh))
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        let chars: Vec<char> = canon.chars().collect();
        if chars.len() < n {
            return false;
        }
        let mut h: u64 = 0;
        for &c in &chars[..n] {
            h = h
                .wrapping_mul(RK_BASE)
                .wrapping_add(u64::from(c as u32) + 1);
        }
        let mh0 = fast_mix(h);
        if (use_l1 && self.contains_ngram_l1(mh0)) || (!use_l1 && self.contains_ngram_l2(mh0)) {
            return true;
        }
        for i in n..chars.len() {
            let c_out = u64::from(chars[i - n] as u32) + 1;
            let c_in = u64::from(chars[i] as u32) + 1;
            h = h
                .wrapping_mul(RK_BASE)
                .wrapping_add(c_in)
                .wrapping_sub(c_out.wrapping_mul(self.rk_base_pow));
            let mh = fast_mix(h);
            if (use_l1 && self.contains_ngram_l1(mh)) || (!use_l1 && self.contains_ngram_l2(mh)) {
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
