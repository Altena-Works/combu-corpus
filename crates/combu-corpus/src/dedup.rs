//! Exact (SHA-256) and near-duplicate (64-bit SimHash + 4-band LSH) deduplication.
//!
//! By the pigeonhole principle, two 64-bit SimHash fingerprints with Hamming distance `<= 3`
//! MUST agree identically on at least one of the four 16-bit bands (`bits 0..16`, `16..32`,
//! `32..48`, `48..64`). Indexing those 4 bands guarantees **0 false negatives** for
//! `max_hamming <= 3` while checking only a tiny candidate bucket per document.

use std::collections::{HashMap, HashSet};

use crate::normalize::canonical_for_match;
use crate::sha256::{hash64, mix64, sha256, FastBuildHasher};

/// Precomputed SWAR lookup table: maps an 8-bit byte into 8 packed 8-bit lane counters (0 or 1).
const fn build_byte_swar_lut() -> [u64; 256] {
    let mut lut = [0u64; 256];
    let mut v = 0usize;
    while v < 256 {
        let mut word = 0u64;
        let mut b = 0usize;
        while b < 8 {
            if ((v >> b) & 1) != 0 {
                word |= 1u64 << (b * 8);
            }
            b += 1;
        }
        lut[v] = word;
        v += 1;
    }
    lut
}

static SWAR_LUT: [u64; 256] = build_byte_swar_lut();

#[inline]
fn flush_swar_lanes(lanes: &mut [u64; 8], totals: &mut [u32; 64]) {
    for (chunk, lane) in lanes.iter_mut().enumerate() {
        let w = *lane;
        let base = chunk * 8;
        totals[base] += (w & 0xFF) as u32;
        totals[base + 1] += ((w >> 8) & 0xFF) as u32;
        totals[base + 2] += ((w >> 16) & 0xFF) as u32;
        totals[base + 3] += ((w >> 24) & 0xFF) as u32;
        totals[base + 4] += ((w >> 32) & 0xFF) as u32;
        totals[base + 5] += ((w >> 40) & 0xFF) as u32;
        totals[base + 6] += ((w >> 48) & 0xFF) as u32;
        totals[base + 7] += ((w >> 56) & 0xFF) as u32;
        *lane = 0;
    }
}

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
    exact_seen: HashSet<[u8; 16], FastBuildHasher>,
    fingerprints: Vec<u64>,
    bands: [HashMap<u16, Vec<u32>, FastBuildHasher>; 4],
}

impl Deduplicator {
    pub fn new(enable_exact: bool, enable_near: bool, max_hamming: u32) -> Self {
        Self {
            enable_exact,
            enable_near,
            max_hamming: max_hamming.min(3),
            exact_seen: HashSet::with_hasher(FastBuildHasher::default()),
            fingerprints: Vec::new(),
            bands: [
                HashMap::with_hasher(FastBuildHasher::default()),
                HashMap::with_hasher(FastBuildHasher::default()),
                HashMap::with_hasher(FastBuildHasher::default()),
                HashMap::with_hasher(FastBuildHasher::default()),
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
    compute_fingerprint_canonical(&canon, compute_simhash)
}

/// Compute `(sha256_prefix, simhash64)` from an already-canonicalized string (avoids double canonicalization).
pub fn compute_fingerprint_canonical(canon: &str, compute_simhash: bool) -> ([u8; 16], u64) {
    let digest = sha256(canon.as_bytes());
    let mut prefix = [0u8; 16];
    prefix.copy_from_slice(&digest[..16]);
    let sh = if compute_simhash { simhash64(canon) } else { 0 };
    (prefix, sh)
}

/// 64-bit character 4-gram SimHash over up to 1,500 alphanumeric/CJK characters (stride 1)
/// using stack buffers and 8-way SWAR lane accumulation (zero heap allocations, branchless).
pub fn simhash64(canonical_text: &str) -> u64 {
    let mut lanes = [0u64; 8];
    let mut totals = [0u32; 64];
    let mut total_feats = 0u32;
    let mut batch = 0u32;

    if canonical_text.is_ascii() {
        let mut buf = [0u8; 1500];
        let mut len = 0usize;
        for &b in canonical_text.as_bytes() {
            if b.is_ascii_alphanumeric() {
                buf[len] = b;
                len += 1;
                if len == 1500 {
                    break;
                }
            }
        }
        if len == 0 {
            return 0;
        }
        if len < 4 {
            return hash64(canonical_text.as_bytes());
        }
        for i in 0..=(len - 4) {
            let packed = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
            let h = mix64(u64::from(packed) ^ 0x9E37_79B9_7F4A_7C15);
            lanes[0] += SWAR_LUT[(h & 0xFF) as usize];
            lanes[1] += SWAR_LUT[((h >> 8) & 0xFF) as usize];
            lanes[2] += SWAR_LUT[((h >> 16) & 0xFF) as usize];
            lanes[3] += SWAR_LUT[((h >> 24) & 0xFF) as usize];
            lanes[4] += SWAR_LUT[((h >> 32) & 0xFF) as usize];
            lanes[5] += SWAR_LUT[((h >> 40) & 0xFF) as usize];
            lanes[6] += SWAR_LUT[((h >> 48) & 0xFF) as usize];
            lanes[7] += SWAR_LUT[(h >> 56) as usize];
            total_feats += 1;
            batch += 1;
            if batch == 250 {
                flush_swar_lanes(&mut lanes, &mut totals);
                batch = 0;
            }
        }
    } else {
        let mut buf = [0u32; 1500];
        let mut len = 0usize;
        for c in canonical_text.chars() {
            if c.is_alphanumeric() {
                buf[len] = c as u32;
                len += 1;
                if len == 1500 {
                    break;
                }
            }
        }
        if len == 0 {
            return 0;
        }
        if len < 4 {
            return hash64(canonical_text.as_bytes());
        }
        for i in 0..=(len - 4) {
            let w0 = u64::from(buf[i]) | (u64::from(buf[i + 1]) << 32);
            let w1 = u64::from(buf[i + 2]) | (u64::from(buf[i + 3]) << 32);
            let h = mix64(w0 ^ w1.rotate_left(17) ^ 0x9E37_79B9_7F4A_7C15);
            lanes[0] += SWAR_LUT[(h & 0xFF) as usize];
            lanes[1] += SWAR_LUT[((h >> 8) & 0xFF) as usize];
            lanes[2] += SWAR_LUT[((h >> 16) & 0xFF) as usize];
            lanes[3] += SWAR_LUT[((h >> 24) & 0xFF) as usize];
            lanes[4] += SWAR_LUT[((h >> 32) & 0xFF) as usize];
            lanes[5] += SWAR_LUT[((h >> 40) & 0xFF) as usize];
            lanes[6] += SWAR_LUT[((h >> 48) & 0xFF) as usize];
            lanes[7] += SWAR_LUT[(h >> 56) as usize];
            total_feats += 1;
            batch += 1;
            if batch == 250 {
                flush_swar_lanes(&mut lanes, &mut totals);
                batch = 0;
            }
        }
    }

    if batch > 0 {
        flush_swar_lanes(&mut lanes, &mut totals);
    }

    let mut out = 0u64;
    for (bit, &ones) in totals.iter().enumerate() {
        if ones * 2 > total_feats {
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
