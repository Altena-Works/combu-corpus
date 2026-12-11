//! Zero-dependency (`std`-only) integration tests verifying:
//! 1. Preservation of true NFKC-decomposing CJK Compatibility Ideographs in `NormMode::Safe`
//! 2. Exact document-by-document parity of `DecontamIndex` against an independent brute-force reference
//! 3. ID-tracked OPH-64 MinHash LSH Jaccard S-curve & full-document tail-edit detection (>2,500 chars)
//! 4. Bit-exact determinism between `threads = 1` and `threads = 8`

use std::collections::HashSet;

use combu_corpus::decontam::DecontamIndex;
use combu_corpus::dedup::{DedupOutcome, Deduplicator};
use combu_corpus::normalize::{canonical_for_match, normalize_text, NormMode};
use combu_corpus::sha256::mix64;

struct Rng64(u64);
impl Rng64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.0)
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next() as usize) % bound
    }
}

#[test]
fn safe_mode_preserves_true_nfkc_decomposing_cjk_compat_ideographs() {
    let compat_kanji: &[char] = &[
        '\u{F900}', '\u{F901}', '\u{FA10}', '\u{FA12}', '\u{FA15}', '\u{FA16}', '\u{FA17}',
        '\u{FA18}', '\u{FA19}', '\u{FA1A}', '\u{FA1B}', '\u{FA1C}', '\u{FA1D}', '\u{FA1E}',
        '\u{FA20}', '\u{FA22}', '\u{FA25}', '\u{FA26}', '\u{FA2A}', '\u{FA2B}',
    ];
    let mut input = String::from("ＡＢＣ１２３\u{3000}ｶﾀｶﾅ ﾃｽﾄ\u{200B}\u{FEFF}：");
    for &c in compat_kanji {
        input.push(c);
    }
    let out = normalize_text(&input, NormMode::Safe);
    assert!(out.contains("ABC123"));
    assert!(out.contains("カタカナ テスト"));
    assert!(!out.contains('\u{200B}') && !out.contains('\u{FEFF}'));
    for &c in compat_kanji {
        assert!(out.contains(c), "Safe mode dropped U+{:04X}", c as u32);
    }
}

#[test]
fn decontam_matches_independent_bruteforce_reference_exactly() {
    let n = 13usize;
    let mut items = Vec::new();
    for i in 0..100 {
        items.push(format!("固有評価項目番号{i:04}における検証用文章である。"));
    }
    items.push("短文評価九文字項目".to_string());

    let mut idx = DecontamIndex::new(n);
    let mut ref_exact = HashSet::new();
    let mut ref_ngrams = HashSet::new();
    for raw in &items {
        idx.add_text(raw);
        let c = canonical_for_match(raw);
        let chars: Vec<char> = c.chars().collect();
        ref_exact.insert(c);
        if chars.len() >= n {
            for w in chars.windows(n) {
                ref_ngrams.insert(w.iter().collect::<String>());
            }
        }
    }

    let mut docs = Vec::new();
    for i in 0..300 {
        docs.push(format!(
            "一般的な技術解説文書{i}であり、ベンチマーク文字列は一切含まれていない。"
        ));
    }
    for it in items.iter().take(50) {
        docs.push(format!("導入文。{it}結論部分。"));
    }
    docs.push("短文評価九文字項目".to_string());

    for doc in &docs {
        let c = canonical_for_match(doc);
        let chars: Vec<char> = c.chars().collect();
        let ref_hit = ref_exact.contains(&c)
            || (chars.len() >= n
                && chars
                    .windows(n)
                    .any(|w| ref_ngrams.contains(&w.iter().collect::<String>())));
        assert_eq!(idx.is_contaminated(doc), ref_hit, "parity mismatch on doc");
    }
}

#[test]
fn oph64_covers_full_long_document_beyond_1500_chars() {
    let mut rng = Rng64(99);
    let vocab = [
        "compiler",
        "pipeline",
        "sequence",
        "memory",
        "corpus",
        "kernel",
        "throughput",
        "quantization",
        "tokenization",
        "benchmark",
        "deterministic",
        "parallel",
        "streaming",
        "vector",
        "matrix",
        "attention",
        "recurrence",
        "gradient",
        "architecture",
        "unicode",
    ];
    let mut long_doc = String::new();
    for _ in 0..500 {
        long_doc.push_str(vocab[rng.usize(vocab.len())]);
        long_doc.push(' ');
    }
    assert!(long_doc.len() > 3500);

    let mut dd = Deduplicator::new(true, true, 3);
    assert!(matches!(
        dd.check_and_insert(&long_doc),
        DedupOutcome::Unique { .. }
    ));

    // Tiny edit at char > 3500 must still be detected as NearDuplicate
    let tail_minor = format!("{long_doc} tail_marker_v1");
    assert_eq!(
        dd.check_and_insert(&tail_minor),
        DedupOutcome::NearDuplicate
    );

    // Major rewrite of the second half (past char 1,500) must NOT be falsely merged as NearDuplicate!
    let half = long_doc.len() / 2;
    let mut rewritten = long_doc[..half].to_string();
    for k in 0..350 {
        rewritten.push_str(&format!(" uniquehalf{k}xyz"));
    }
    assert!(
        matches!(dd.check_and_insert(&rewritten), DedupOutcome::Unique { .. }),
        "second-half rewrite past 1500 chars was falsely collapsed as duplicate"
    );
}

#[test]
fn canonical_for_match_lowercases_compat_expansions() {
    use combu_corpus::normalize::canonical_for_match;
    assert_eq!(
        canonical_for_match("Of\u{FB01}ce"),
        canonical_for_match("office")
    );
    assert_eq!(
        canonical_for_match("10\u{339E} A\u{FF22}C"),
        canonical_for_match("10km abc")
    );
}

#[test]
fn malformed_unicode_escape_does_not_panic() {
    use combu_corpus::io::extract_jsonl_doc;
    let pat = "\"text\"";
    // Malformed \u followed by multi-byte UTF-8 char must never panic on char boundary
    let line = "{\"text\":\"hello\\u000éworld\"}";
    let _ = extract_jsonl_doc(line, pat, false);
}

#[test]
fn bit_exact_determinism_1t_vs_8t_multichunk() {
    use combu_corpus::{run_clean_pipeline, PipelineConfig};
    let tmp = std::env::temp_dir().join(format!("combu_corpus_det_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir tmp");

    let in_path = tmp.join("multi_chunk.jsonl");
    let dec_path = tmp.join("eval_decontam.txt");
    std::fs::write(
        &dec_path,
        "this specific benchmark evaluation sentence must be removed\n",
    )
    .expect("write decontam");

    // Build > 1.2 MiB JSONL so the 1 MiB chunker splits across multiple chunks
    let words = [
        "mountain", "river", "forest", "ocean", "bridge", "station", "library", "garden", "kernel",
        "memory", "stream", "parser", "filter", "vector", "matrix", "signal", "morning", "evening",
        "winter", "summer", "autumn", "spring", "planet", "galaxy", "science", "history",
        "culture", "language", "network", "system", "design", "method",
    ];
    let mut raw = Vec::with_capacity(1_400_000);
    let mut i = 0usize;
    while raw.len() < 1_250_000 {
        let sep = if i.is_multiple_of(3) { "\r\n" } else { "\n" };
        if i.is_multiple_of(40) {
            raw.extend_from_slice(
                format!(
                    "{{\"text\":\"Intro text before this specific benchmark evaluation sentence must be removed and suffix {i}.\"}}{sep}"
                )
                .as_bytes(),
            );
        } else if i.is_multiple_of(25) {
            raw.extend_from_slice(
                format!(
                    "{{\"text\":\"Repeated deterministic paragraph about Rust systems programming and Japanese corpus quality gates with stable tokens.\"}}{sep}"
                )
                .as_bytes(),
            );
        } else {
            let mut h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            let mut s = String::with_capacity(320);
            for _ in 0..40 {
                h ^= h >> 12;
                h ^= h << 25;
                h ^= h >> 27;
                let w = words[((h.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 59) as usize) & 31];
                if !s.is_empty() {
                    s.push(' ');
                }
                s.push_str(w);
            }
            raw.extend_from_slice(format!("{{\"text\":\"{s}.\"}}{sep}").as_bytes());
        }
        i += 1;
    }
    std::fs::write(&in_path, &raw).expect("write multi_chunk.jsonl");

    let out_1t = tmp.join("out_1t");
    let out_8t = tmp.join("out_8t");
    let make_cfg = |output_dir: std::path::PathBuf, threads: usize| PipelineConfig {
        inputs: vec![in_path.clone()],
        output_dir,
        decontam_files: vec![dec_path.clone()],
        val_ratio: 0.05,
        threads,
        ..PipelineConfig::default()
    };

    let m1 = run_clean_pipeline(&make_cfg(out_1t.clone(), 1)).expect("1T clean");
    let m8 = run_clean_pipeline(&make_cfg(out_8t.clone(), 8)).expect("8T clean");

    assert_eq!(
        std::fs::read(out_1t.join("train.jsonl")).unwrap(),
        std::fs::read(out_8t.join("train.jsonl")).unwrap(),
        "train.jsonl 1T vs 8T byte mismatch"
    );
    assert_eq!(
        std::fs::read(out_1t.join("val.jsonl")).unwrap(),
        std::fs::read(out_8t.join("val.jsonl")).unwrap(),
        "val.jsonl 1T vs 8T byte mismatch"
    );
    assert_eq!(m1.train_docs, m8.train_docs);
    assert_eq!(m1.val_docs, m8.val_docs);
    assert_eq!(m1.drop_reasons, m8.drop_reasons);
    assert!(m1.train_docs > 100);
    assert!(m1.val_docs > 0);
    let _ = std::fs::remove_dir_all(&tmp);
}
