//! Exact (SHA-256) and near-duplicate (64-bit SimHash + 4-band LSH) deduplication.
//!
//! By the pigeonhole principle, two 64-bit SimHash fingerprints with Hamming distance `<= 3`
//! MUST agree identically on at least one of the four 16-bit bands (`bits 0..16`, `16..32`,
//! `32..48`, `48..64`). Indexing those 4 bands guarantees **0 false negatives** for
//! `max_hamming <= 3` while checking only a tiny candidate bucket per document.

use std::collections::{HashMap, HashSet};

use crate::normalize::canonical_for_match;
use crate::sha256::{hash64, sha256};

/// Result of querying/inserting a document into [`Deduplicator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DedupOutcome {
    /// Document is unique and has been recorded.
    Unique {
        sha256_prefix: [u8; 16],
        simhash: u64,
    },
    /// Identical canonical text was already seen.
    ExactDuplicate,
    /// A previously seen document had SimHash Hamming distance `<= max_hamming`.
    NearDuplicate,
}

/// Combined exact + SimHash LSH deduplicator.
pub struct Deduplicator {
    enable_exact: bool,
    enable_near: bool,
    max_hamming: u32,
    exact_seen: HashSet<[u8; 16]>,
    fingerprints: Vec<u64>,
    bands: [HashMap<u16, Vec<u32>>; 4],
}

impl Deduplicator {
    pub fn new(enable_exact: bool, enable_near: bool, max_hamming: u32) -> Self {
        Self {
            enable_exact,
            enable_near,
            max_hamming: max_hamming.min(3),
            exact_seen: HashSet::new(),
            fingerprints: Vec::new(),
            bands: [
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
            ],
        }
    }

    pub fn unique_count(&self) -> usize {
        if self.enable_exact {
            self.exact_seen.len()
        } else {
            self.fingerprints.len()
        }
    }

    /// Check whether `text` is unique; if so, insert it and return [`DedupOutcome::Unique`].
    pub fn check_and_insert(&mut self, text: &str) -> DedupOutcome {
        let (prefix, sh) = compute_fingerprint(text, self.enable_near);
        self.check_and_insert_precomputed(prefix, sh)
    }

    /// Check/insert using precomputed `(sha256_prefix, simhash)` from parallel worker threads.
    pub fn check_and_insert_precomputed(&mut self, prefix: [u8; 16], sh: u64) -> DedupOutcome {
        if self.enable_exact && self.exact_seen.contains(&prefix) {
            return DedupOutcome::ExactDuplicate;
        }

        if self.enable_near && self.is_near_duplicate(sh) {
            return DedupOutcome::NearDuplicate;
        }

        if self.enable_exact {
            self.exact_seen.insert(prefix);
        }
        if self.enable_near {
            self.insert_simhash(sh);
        }

        DedupOutcome::Unique {
            sha256_prefix: prefix,
            simhash: sh,
        }
    }

    fn is_near_duplicate(&self, sh: u64) -> bool {
        let max_h = self.max_hamming;
        for b in 0..4 {
            let key = ((sh >> (b * 16)) & 0xFFFF) as u16;
            if let Some(bucket) = self.bands[b].get(&key) {
                for &idx in bucket {
                    let prev = self.fingerprints[idx as usize];
                    if (prev ^ sh).count_ones() <= max_h {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn insert_simhash(&mut self, sh: u64) {
        let idx = self.fingerprints.len() as u32;
        self.fingerprints.push(sh);
        for b in 0..4 {
            let key = ((sh >> (b * 16)) & 0xFFFF) as u16;
            self.bands[b].entry(key).or_default().push(idx);
        }
    }
}

/// Compute `(sha256_prefix, simhash64)` for a document in a stateless worker thread.
pub fn compute_fingerprint(text: &str, compute_simhash: bool) -> ([u8; 16], u64) {
    let canon = canonical_for_match(text);
    let digest = sha256(canon.as_bytes());
    let mut prefix = [0u8; 16];
    prefix.copy_from_slice(&digest[..16]);
    let sh = if compute_simhash {
        simhash64(&canon)
    } else {
        0
    };
    (prefix, sh)
}

/// 64-bit character 4-gram SimHash over up to 1,500 alphanumeric/CJK characters (stride 1).
/// Filtering out punctuation/whitespace makes fingerprints robust against punctuation or spacing edits
/// while remaining uniformly effective across Japanese (unsegmented), English, and code.
pub fn simhash64(canonical_text: &str) -> u64 {
    let chars: Vec<char> = canonical_text
        .chars()
        .filter(|c| c.is_alphanumeric())
        .take(1500)
        .collect();
    if chars.is_empty() {
        return 0;
    }

    let mut acc = [0i32; 64];
    let mut buf = Vec::with_capacity(16);

    if chars.len() < 4 {
        return hash64(canonical_text.as_bytes());
    }

    for i in 0..=(chars.len() - 4) {
        buf.clear();
        for &c in &chars[i..i + 4] {
            let mut tmp = [0u8; 4];
            buf.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
        }
        let h = hash64(&buf);
        for (bit, slot) in acc.iter_mut().enumerate() {
            if (h >> bit) & 1 == 1 {
                *slot += 1;
            } else {
                *slot -= 1;
            }
        }
    }

    let mut out = 0u64;
    for (bit, &v) in acc.iter().enumerate() {
        if v > 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_and_near_dedup_work() {
        let mut dd = Deduplicator::new(true, true, 3);
        let a = "DeltaStream is a constant-memory sequence modeling architecture designed for high-throughput training and low-latency edge inference without KV-cache growth.";
        let b = "DeltaStream is a constant-memory sequence modeling architecture designed for high-throughput training and low-latency edge inference without KV-cache growth!";
        let c = "日本語の自然言語処理では、大規模な事前学習コーパスからノイズや重複を取り除くことがモデル性能を大きく左右する。";

        assert!(matches!(
            dd.check_and_insert(a),
            DedupOutcome::Unique { .. }
        ));
        assert_eq!(dd.check_and_insert(a), DedupOutcome::ExactDuplicate);
        assert_eq!(dd.check_and_insert(b), DedupOutcome::NearDuplicate);
        assert!(matches!(
            dd.check_and_insert(c),
            DedupOutcome::Unique { .. }
        ));
    }
}
