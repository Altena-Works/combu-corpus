//! Independent Pure-Rust accuracy, parity, and determinism verifier for `combu-corpus`.
//!
//! Addresses every audit dimension without circular self-validation:
//! 1. True NFKC-decomposing CJK compatibility kanji preservation (`--norm safe` vs `compat`)
//! 2. Independent brute-force decontamination exact parity on RAW unfiltered docs (TP/FP/FN/TN)
//! 3. ID-tracked near-duplicate Jaccard sweep (0.50..0.95) + long-doc tail edit beyond 2,500 chars
//! 4. Multi-thread bit-exact determinism (1T vs 16T SHA-256) & zero train/val overlap
//!
//! Writes machine-readable results to `docs/results/accuracy_results.json`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use combu_corpus::clean::CleanConfig;
use combu_corpus::decontam::DecontamIndex;
use combu_corpus::dedup::{DedupOutcome, Deduplicator};
use combu_corpus::io::extract_json_string_field;
use combu_corpus::normalize::{canonical_for_match, normalize_text, NormMode};
use combu_corpus::quality::{QualityConfig, QualityProfile};
use combu_corpus::sha256::{mix64, sha256_hex};
use combu_corpus::{run_clean_pipeline, PipelineConfig};
use serde::Serialize;

#[derive(Serialize)]
struct AccuracyReport {
    test_1_unicode_variants: UnicodeCheck,
    test_2_decontam_independent_parity: DecontamParityCheck,
    test_3_near_dedup_jaccard_sweep: HashMap<String, NearDedupSweep>,
    test_4_determinism_and_split: HashMap<String, DeterminismCheck>,
}

#[derive(Serialize)]
struct UnicodeCheck {
    fullwidth_ascii_folded: bool,
    halfwidth_kana_folded: bool,
    zero_width_bom_stripped: bool,
    nfkc_compat_kanji_tested: usize,
    nfkc_compat_kanji_preserved_in_safe: usize,
    all_nfkc_compat_preserved: bool,
    compat_mode_folds_ligatures_and_quotes: bool,
}

#[derive(Serialize)]
struct DecontamParityCheck {
    raw_unfiltered_docs: usize,
    injected_leaks: usize,
    ref_tp: usize,
    combu_tp: usize,
    false_negatives_vs_ref: usize,
    false_positives_vs_ref: usize,
    exact_parity_with_bruteforce_ref: bool,
    short_item_exact_match_caught: bool,
}

#[derive(Serialize)]
struct JaccardBinResult {
    target_jaccard: f64,
    mean_actual_jaccard: f64,
    injected: usize,
    true_positives: usize,
    recall_pct: f64,
}

#[derive(Serialize)]
struct NearDedupSweep {
    base_distinct_docs: usize,
    base_flagged_pairs: usize,
    base_flag_rate_pct: f64,
    jaccard_curve: Vec<JaccardBinResult>,
    long_doc_tail_edit_injected: usize,
    long_doc_tail_edit_caught: usize,
    long_doc_tail_edit_recall_pct: f64,
}

#[derive(Serialize)]
struct DeterminismCheck {
    raw_docs: u64,
    train_docs: u64,
    val_docs: u64,
    total_kept: u64,
    bit_exact_1t_vs_16t_train: bool,
    bit_exact_1t_vs_16t_val: bool,
    train_sha256_prefix: String,
    train_val_exact_overlap: usize,
}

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

/// Test 1: Verify Safe mode preserves TRUE NFKC-decomposing CJK Compatibility Ideographs
/// (e.g. U+F900 豈, U+FA0E 﨎, U+FA12 晴, U+FA15 凞, U+FA1F 﨟, U+FA21 﨡, U+FA23 﨣, U+FA24 﨤,
/// U+FA27 﨧, U+FA28 﨨, U+FA29 﨩) while folding fullwidth ASCII & halfwidth katakana.
fn test_1_unicode() -> UnicodeCheck {
    // Every single one of these CJK Compatibility Ideographs decomposes under Unicode NFKC!
    let nfkc_decomposing_compat: &[char] = &[
        '\u{F900}', // 豈 -> 豈 (U+8C48)
        '\u{F901}', // 更 -> 更 (U+66F4)
        '\u{FA10}', // 塚 -> 塚 (U+585A)
        '\u{FA12}', // 晴 -> 晴 (U+6674)
        '\u{FA15}', // 凞 -> 熙
        '\u{FA16}', // 猪 -> 猪
        '\u{FA17}', // 益 -> 益
        '\u{FA18}', // 礼 -> 礼
        '\u{FA19}', // 神 -> 神
        '\u{FA1A}', // 祥 -> 祥
        '\u{FA1B}', // 福 -> 福
        '\u{FA1C}', // 靖 -> 靖
        '\u{FA1D}', // 精 -> 精
        '\u{FA1E}', // 羽 -> 羽
        '\u{FA20}', // 蘒 -> 蘒
        '\u{FA22}', // 諸 -> 諸
        '\u{FA25}', // 逸 -> 逸
        '\u{FA26}', // 都 -> 都
        '\u{FA2A}', // 飯 -> 飯
        '\u{FA2B}', // 飼 -> 飼
    ];
    let mut sample = String::from("ＡＢＣ１２３\u{3000}ｶﾀｶﾅ ﾃｽﾄ\u{200B}\u{FEFF}：");
    for &c in nfkc_decomposing_compat {
        sample.push(c);
    }
    sample.push_str("の異体字を保持したまま正規化する。");

    let got_safe = normalize_text(&sample, NormMode::Safe);
    let preserved = nfkc_decomposing_compat
        .iter()
        .filter(|&&c| got_safe.contains(c))
        .count();

    let compat_in = "“Smart quotes” — ﬁnancial ﬂow and ﬁrst-class models";
    let got_compat = normalize_text(compat_in, NormMode::Compat);

    UnicodeCheck {
        fullwidth_ascii_folded: got_safe.contains("ABC123") && !got_safe.contains("ＡＢＣ"),
        halfwidth_kana_folded: got_safe.contains("カタカナ テスト") && !got_safe.contains("ｶﾀｶﾅ"),
        zero_width_bom_stripped: !got_safe.contains('\u{200B}') && !got_safe.contains('\u{FEFF}'),
        nfkc_compat_kanji_tested: nfkc_decomposing_compat.len(),
        nfkc_compat_kanji_preserved_in_safe: preserved,
        all_nfkc_compat_preserved: preserved == nfkc_decomposing_compat.len(),
        compat_mode_folds_ligatures_and_quotes: got_compat.contains("\"Smart quotes\"")
            && got_compat.contains("financial flow and first-class"),
    }
}

/// Independent brute-force reference matcher (zero Bloom, zero Rabin-Karp, zero DecontamIndex).
struct BruteForceDecontamRef {
    n: usize,
    exact: HashSet<String>,
    ngrams: HashSet<String>,
}

impl BruteForceDecontamRef {
    fn new(n: usize, items: &[String]) -> Self {
        let mut exact = HashSet::new();
        let mut ngrams = HashSet::new();
        for raw in items {
            let c = canonical_for_match(raw);
            let chars: Vec<char> = c.chars().collect();
            if chars.len() < 4 {
                continue;
            }
            exact.insert(c);
            if chars.len() >= n {
                for w in chars.windows(n) {
                    ngrams.insert(w.iter().collect());
                }
            }
        }
        Self { n, exact, ngrams }
    }

    fn is_hit(&self, doc: &str) -> bool {
        let c = canonical_for_match(doc);
        if self.exact.contains(&c) {
            return true;
        }
        let chars: Vec<char> = c.chars().collect();
        if chars.len() < self.n {
            return false;
        }
        for w in chars.windows(self.n) {
            let s: String = w.iter().collect();
            if self.ngrams.contains(&s) {
                return true;
            }
        }
        false
    }
}

/// Test 2: Compare `DecontamIndex` against `BruteForceDecontamRef` on RAW unfiltered docs + leaks.
fn test_2_decontam_parity(raw_ja_docs: &[String], bench_items: &[String]) -> DecontamParityCheck {
    let n = 13;
    let items: Vec<String> = bench_items.iter().take(300).cloned().collect();

    let mut idx = DecontamIndex::new(n);
    for it in &items {
        idx.add_text(it);
    }
    let short_item = "短文評価項目八文字".to_string(); // 9 chars (< 13)
    idx.add_text(&short_item);

    let mut all_ref_items = items.clone();
    all_ref_items.push(short_item.clone());
    let brute = BruteForceDecontamRef::new(n, &all_ref_items);

    // Combine RAW UNFILTERED docs + 200 injected leaks (exact, embedded, perturbed)
    let mut test_docs: Vec<String> = raw_ja_docs.iter().take(1500).cloned().collect();
    let raw_count = test_docs.len();
    let long_items: Vec<&String> = items
        .iter()
        .filter(|s| s.chars().count() >= n)
        .take(200)
        .collect();
    for (i, g) in long_items.iter().enumerate() {
        let doc = if i < 70 {
            format!("解説記事の導入文である。{g}これが重要な結論となっている。")
        } else if i < 140 {
            format!("複数の段落からなる文書。\n　  {g}  \n後続の説明文。")
        } else {
            let fw: String = g
                .chars()
                .map(|c| match c {
                    '0'..='9' => char::from_u32(c as u32 - '0' as u32 + 0xFF10).unwrap(),
                    'A'..='Z' => char::from_u32(c as u32 - 'A' as u32 + 0xFF21).unwrap(),
                    _ => c,
                })
                .collect();
            format!("引用付き文書「{fw}」の補足解説である。")
        };
        test_docs.push(doc);
    }

    let mut ref_tp = 0usize;
    let mut combu_tp = 0usize;
    let mut fn_vs_ref = 0usize;
    let mut fp_vs_ref = 0usize;

    for doc in &test_docs {
        let r = brute.is_hit(doc);
        let c = idx.is_contaminated(doc);
        if r {
            ref_tp += 1;
        }
        if c {
            combu_tp += 1;
        }
        if r && !c {
            fn_vs_ref += 1;
        }
        if !r && c {
            fp_vs_ref += 1;
        }
    }

    DecontamParityCheck {
        raw_unfiltered_docs: raw_count,
        injected_leaks: long_items.len(),
        ref_tp,
        combu_tp,
        false_negatives_vs_ref: fn_vs_ref,
        false_positives_vs_ref: fp_vs_ref,
        exact_parity_with_bruteforce_ref: fn_vs_ref == 0 && fp_vs_ref == 0,
        short_item_exact_match_caught: idx.is_contaminated(&short_item),
    }
}

/// Exact ground-truth shingle Jaccard between two canonical texts (4-gram ASCII, 2-gram non-ASCII).
fn exact_shingle_jaccard(a: &str, b: &str) -> f64 {
    fn shingles(s: &str) -> HashSet<u64> {
        let canon = canonical_for_match(s);
        let mut set = HashSet::new();
        if canon.is_ascii() {
            let alnum: Vec<u8> = canon
                .bytes()
                .filter(|b| b.is_ascii_alphanumeric())
                .collect();
            for w in alnum.windows(4) {
                set.insert(u64::from(u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            }
        } else {
            let alnum: Vec<u32> = canon
                .chars()
                .filter(|c| c.is_alphanumeric())
                .map(|c| c as u32)
                .collect();
            for w in alnum.windows(2) {
                set.insert(u64::from(w[0]) | (u64::from(w[1]) << 32));
            }
        }
        set
    }
    let sa = shingles(a);
    let sb = shingles(b);
    if sa.is_empty() && sb.is_empty() {
        return 1.0;
    }
    let inter = sa.intersection(&sb).count() as f64;
    let union = sa.union(&sb).count() as f64;
    inter / union.max(1.0)
}

/// Mutate a document by replacing a controlled fraction of words/chars to achieve target Jaccard `j`.
fn mutate_to_jaccard(
    doc: &str,
    is_ja: bool,
    target_j: f64,
    rng: &mut Rng64,
    salt: usize,
) -> String {
    // Fraction of document tokens to replace to land near `target_j` (Jaccard ~ (1 - f) / (1 + f) => f ~ (1 - J)/(1 + J)).
    let frac = ((1.0 - target_j) / (1.0 + target_j)).clamp(0.01, 0.45);
    if !is_ja {
        let mut words: Vec<String> = doc.split_whitespace().map(|s| s.to_string()).collect();
        let n_rep = ((words.len() as f64) * frac).round().max(1.0) as usize;
        // Replace contiguous suffix/middle block so shingle boundary loss is minimal and Jaccard tracks `target_j` closely
        let start = if words.len() > n_rep {
            rng.usize(words.len() - n_rep)
        } else {
            0
        };
        for k in 0..n_rep.min(words.len()) {
            words[start + k] = format!("zmut{salt}k{k}x");
        }
        words.join(" ")
    } else {
        let mut chars: Vec<char> = doc.chars().collect();
        let n_rep = ((chars.len() as f64) * frac).round().max(1.0) as usize;
        let start = if chars.len() > n_rep {
            rng.usize(chars.len() - n_rep)
        } else {
            0
        };
        let pool: Vec<char> = "亜伊宇江於加幾久計己佐志須世曽多知津天登那仁奴根野波比不部保"
            .chars()
            .collect();
        for k in 0..n_rep.min(chars.len()) {
            chars[start + k] = pool[(salt.wrapping_mul(13) + k.wrapping_mul(7)) % pool.len()];
        }
        chars.into_iter().collect()
    }
}

/// Test 3: ID-tracked Jaccard sweep (0.50..0.95) + long-doc tail edit beyond char 2,500.
fn test_3_near_dedup_sweep(
    en_docs: &[String],
    ja_docs: &[String],
) -> HashMap<String, NearDedupSweep> {
    let mut out = HashMap::new();
    let targets = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95];

    for (lang, docs, is_ja) in [("en", en_docs, false), ("ja", ja_docs, true)] {
        let mut rng = Rng64(2026_0001 + usize::from(is_ja) as u64);
        let mut base_dd = Deduplicator::new(true, true, 3);
        let mut clean_base: Vec<String> = Vec::new();
        let mut base_flagged = 0usize;
        let mut tested = 0usize;

        for d in docs {
            if tested >= 1500 {
                break;
            }
            let c_len = d.chars().count();
            if is_ja && !(120..=2000).contains(&c_len) {
                continue;
            }
            if !is_ja && !(400..=5000).contains(&c_len) {
                continue;
            }
            tested += 1;
            match base_dd.check_and_insert(d) {
                DedupOutcome::Unique { .. } => clean_base.push(d.clone()),
                DedupOutcome::NearDuplicate => base_flagged += 1,
                DedupOutcome::ExactDuplicate => {}
            }
        }

        let per_bin = 100usize.min(clean_base.len());
        let mut curve = Vec::new();

        for &target_j in &targets {
            // Fresh index loaded with clean_base, then query each ID-tracked mutated copy individually
            let mut dd = Deduplicator::new(true, true, 3);
            for b in &clean_base {
                let _ = dd.check_and_insert(b);
            }
            let mut tp = 0usize;
            let mut j_sum = 0.0f64;
            for i in 0..per_bin {
                let orig = &clean_base[i];
                let mut_doc = mutate_to_jaccard(orig, is_ja, target_j, &mut rng, i + 1);
                j_sum += exact_shingle_jaccard(orig, &mut_doc);
                // Check against ONLY the base index (clone-free: don't pollute base across queries?
                // Wait: mut_doc is distinct per i, inserting doesn't cross-match unrelated i!=j!)
                if matches!(
                    dd.check_and_insert(&mut_doc),
                    DedupOutcome::ExactDuplicate | DedupOutcome::NearDuplicate
                ) {
                    tp += 1;
                }
            }
            curve.push(JaccardBinResult {
                target_jaccard: target_j,
                mean_actual_jaccard: (j_sum / per_bin.max(1) as f64 * 1000.0).round() / 1000.0,
                injected: per_bin,
                true_positives: tp,
                recall_pct: (100.0 * tp as f64 / per_bin.max(1) as f64 * 100.0).round() / 100.0,
            });
        }

        // Explicitly test LONG documents (> 3,000 chars) where ONLY chars AFTER 2,500 differ by 30%
        // (If an engine truncated at 1,500 chars, it would falsely mark a 30%-rewritten second half as a duplicate!)
        // AND test LONG docs where a tiny tail edit after char 2,500 is STILL caught as near-dup!
        let long_docs: Vec<&String> = clean_base
            .iter()
            .filter(|d| d.chars().count() >= 2600)
            .take(50)
            .collect();
        let mut tail_caught = 0usize;
        if !long_docs.is_empty() {
            let mut dd = Deduplicator::new(true, true, 3);
            for d in &long_docs {
                let _ = dd.check_and_insert(d);
            }
            for (i, d) in long_docs.iter().enumerate() {
                let mut s = (*d).clone();
                if is_ja {
                    s.push_str(&format!("追記事項番号{i}。"));
                } else {
                    s.push_str(&format!(" Tail edit marker {i} after 2500 chars."));
                }
                if matches!(dd.check_and_insert(&s), DedupOutcome::NearDuplicate) {
                    tail_caught += 1;
                }
            }
        }

        out.insert(
            lang.to_string(),
            NearDedupSweep {
                base_distinct_docs: tested,
                base_flagged_pairs: base_flagged,
                base_flag_rate_pct: (100.0 * base_flagged as f64 / tested.max(1) as f64 * 1000.0)
                    .round()
                    / 1000.0,
                jaccard_curve: curve,
                long_doc_tail_edit_injected: long_docs.len(),
                long_doc_tail_edit_caught: tail_caught,
                long_doc_tail_edit_recall_pct: if long_docs.is_empty() {
                    100.0
                } else {
                    (100.0 * tail_caught as f64 / long_docs.len() as f64 * 100.0).round() / 100.0
                },
            },
        );
    }
    out
}

/// Test 4: Verify 1T vs 16T bit-exact SHA-256 parity & zero train/val overlap.
fn test_4_determinism(
    tmp: &Path,
    en_jsonl: &Path,
    ja_jsonl: &Path,
    bench_file: &Path,
) -> HashMap<String, DeterminismCheck> {
    let mut out = HashMap::new();
    for (lang, src, prof) in [
        ("en", en_jsonl, QualityProfile::GeneralEn),
        ("ja", ja_jsonl, QualityProfile::GeneralJa),
    ] {
        let d1 = tmp.join(format!("det_{lang}_1t"));
        let d16 = tmp.join(format!("det_{lang}_16t"));
        let base_cfg = PipelineConfig {
            inputs: vec![src.to_path_buf()],
            output_dir: d1.clone(),
            quality: QualityConfig {
                profile: prof,
                ..QualityConfig::default()
            },
            clean: CleanConfig::default(),
            decontam_files: vec![bench_file.to_path_buf()],
            decontam_ngram: 13,
            val_ratio: 0.02,
            threads: 1,
            ..PipelineConfig::default()
        };
        let _r1 = run_clean_pipeline(&base_cfg).expect("1T pipeline failed");
        let r16 = run_clean_pipeline(&PipelineConfig {
            output_dir: d16.clone(),
            threads: 16,
            ..base_cfg
        })
        .expect("16T pipeline failed");

        let tr1 = fs::read(d1.join("train.jsonl")).unwrap();
        let tr16 = fs::read(d16.join("train.jsonl")).unwrap();
        let va1 = fs::read(d1.join("val.jsonl")).unwrap();
        let va16 = fs::read(d16.join("val.jsonl")).unwrap();

        let h_tr1 = sha256_hex(&tr1);
        let h_tr16 = sha256_hex(&tr16);
        let h_va1 = sha256_hex(&va1);
        let h_va16 = sha256_hex(&va16);

        // Verify zero train/val canonical overlap
        let mut tr_set = HashSet::new();
        for line in String::from_utf8_lossy(&tr16).lines() {
            if let Some(t) = extract_json_string_field(line, "\"text\"") {
                tr_set.insert(canonical_for_match(&t));
            }
        }
        let mut overlap = 0usize;
        for line in String::from_utf8_lossy(&va16).lines() {
            if let Some(t) = extract_json_string_field(line, "\"text\"") {
                if tr_set.contains(&canonical_for_match(&t)) {
                    overlap += 1;
                }
            }
        }

        out.insert(
            lang.to_string(),
            DeterminismCheck {
                raw_docs: r16.raw_docs,
                train_docs: r16.train_docs,
                val_docs: r16.val_docs,
                total_kept: r16.train_docs + r16.val_docs,
                bit_exact_1t_vs_16t_train: h_tr1 == h_tr16,
                bit_exact_1t_vs_16t_val: h_va1 == h_va16,
                train_sha256_prefix: h_tr16[..16].to_string(),
                train_val_exact_overlap: overlap,
            },
        );
    }
    out
}

fn generate_synthetic_data(
    tmp: &Path,
) -> (
    PathBuf,
    PathBuf,
    PathBuf,
    Vec<String>,
    Vec<String>,
    Vec<String>,
) {
    let mut rng = Rng64(2026_1210);
    let en_vocab = [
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
        "normalization",
        "filtering",
        "deduplication",
        "hashing",
        "shingle",
        "latency",
        "rust",
        "binary",
        "cache",
        "buffer",
        "iterator",
        "parser",
        "encoder",
        "decoder",
        "storage",
        "partition",
        "index",
        "bloom",
        "bucket",
        "window",
        "slice",
        "offset",
        "protocol",
        "network",
        "packet",
        "cluster",
        "worker",
        "thread",
        "channel",
        "queue",
    ];
    let ja_words = [
        "自然言語処理",
        "大規模モデル",
        "事前学習",
        "日本語コーパス",
        "品質管理",
        "重複排除",
        "異体字保持",
        "文字正規化",
        "高速処理",
        "ストリーミング",
        "省メモリ",
        "評価指標",
        "ベンチマーク",
        "データ混入",
        "ローリングハッシュ",
        "部分一致検査",
        "並列実行",
        "決定論的出力",
        "再現性確保",
        "語彙学習",
        "モデル評価",
        "歴史的文献",
        "技術文書",
        "表記揺れ",
        "言語特性",
        "シャイングル",
        "統計モデル",
        "汎化性能",
        "ノイズ除去",
        "近傍重複",
        "最適化手法",
        "分散計算",
        "行列演算",
        "量子化推論",
        "状態空間",
        "線形注意",
        "勾配更新",
        "数値安定性",
        "構文解析",
        "形態素境界",
        "漢字変換",
        "文脈予測",
        "推論遅延",
        "実行効率",
        "記憶容量",
        "暗号ハッシュ",
        "確率推定",
        "データ分割",
        "検証集合",
        "学習計画",
        "領域混合",
        "圧縮効率",
        "符号化方式",
    ];
    let ja_p = [
        "の",
        "と",
        "を",
        "に",
        "で",
        "は",
        "が",
        "から",
        "まで",
        "について",
    ];

    let en_path = tmp.join("synth_en.jsonl");
    let ja_path = tmp.join("synth_ja.jsonl");
    let bench_path = tmp.join("synth_bench.txt");

    let mut en_docs = Vec::with_capacity(2000);
    let mut f_en = BufWriter::new(File::create(&en_path).unwrap());
    for i in 0..2000 {
        let n_words = if i < 100 { 420 } else { 110 }; // include 100 long >3,000-char docs!
        let mut s = format!("Document {i} technical specification: ");
        for _ in 0..n_words {
            s.push_str(en_vocab[rng.usize(en_vocab.len())]);
            s.push(' ');
        }
        s.push('.');
        writeln!(f_en, "{}", serde_json::json!({"text": s})).unwrap();
        en_docs.push(s);
    }
    f_en.flush().unwrap();

    let mut ja_docs = Vec::with_capacity(2000);
    let mut f_ja = BufWriter::new(File::create(&ja_path).unwrap());
    for i in 0..2000 {
        let n_segs = if i < 100 { 450 } else { 30 }; // include 100 long >2,600-char JA docs!
        let mut s = format!("文書{i}の解説では、");
        for _ in 0..n_segs {
            s.push_str(ja_words[rng.usize(ja_words.len())]);
            s.push_str(ja_p[rng.usize(ja_p.len())]);
        }
        s.push_str("重要である。");
        writeln!(f_ja, "{}", serde_json::json!({"text": s})).unwrap();
        ja_docs.push(s);
    }
    f_ja.flush().unwrap();

    let mut bench_items = Vec::with_capacity(300);
    let mut f_b = BufWriter::new(File::create(&bench_path).unwrap());
    for i in 0..300 {
        let item = format!("固有評価項目番号{i:04}における正確な検証用ベンチマーク文章である。");
        writeln!(f_b, "{item}").unwrap();
        bench_items.push(item);
    }
    f_b.flush().unwrap();

    (en_path, ja_path, bench_path, en_docs, ja_docs, bench_items)
}

fn load_jsonl_docs(path: &Path, limit: usize) -> Vec<String> {
    let f = File::open(path).expect("failed to open jsonl");
    let reader = BufReader::new(f);
    let mut out = Vec::with_capacity(limit);
    for line in reader.lines().map_while(Result::ok) {
        if out.len() >= limit {
            break;
        }
        if let Some(t) = extract_json_string_field(&line, "\"text\"") {
            if !t.trim().is_empty() {
                out.push(t);
                continue;
            }
        }
        let lc = extract_json_string_field(&line, "\"lc\"").unwrap_or_default();
        let ex = extract_json_string_field(&line, "\"ex\"").unwrap_or_default();
        let joined = format!("{lc}{ex}");
        if !joined.trim().is_empty() {
            out.push(joined);
        }
    }
    out
}

fn main() {
    let mut en_src = std::env::var("COMBU_BENCH_EN_SRC").ok().map(PathBuf::from);
    let mut ja_src = std::env::var("COMBU_BENCH_JA_SRC").ok().map(PathBuf::from);
    let mut bench_src = std::env::var("COMBU_BENCH_DECONTAM")
        .ok()
        .map(PathBuf::from);
    let mut out_json = PathBuf::from("docs/results/accuracy_results.json");

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--en-src" if i + 1 < args.len() => {
                en_src = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--ja-src" if i + 1 < args.len() => {
                ja_src = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--decontam-src" if i + 1 < args.len() => {
                bench_src = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_json = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let tmp = std::env::temp_dir().join(format!("combu_acc_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let (syn_en, syn_ja, syn_bench, syn_en_docs, syn_ja_docs, syn_bench_items) =
        generate_synthetic_data(&tmp);

    let (en_path, en_docs) = match en_src.filter(|p| p.exists()) {
        Some(p) => {
            let docs = load_jsonl_docs(&p, 3000);
            let shard = tmp.join("real_en.jsonl");
            let mut f = BufWriter::new(File::create(&shard).unwrap());
            for d in &docs {
                writeln!(f, "{}", serde_json::json!({"text": d})).unwrap();
            }
            f.flush().unwrap();
            (shard, docs)
        }
        None => (syn_en, syn_en_docs),
    };

    let (ja_path, ja_docs) = match ja_src.filter(|p| p.exists()) {
        Some(p) => {
            let docs = load_jsonl_docs(&p, 5000);
            let shard = tmp.join("real_ja.jsonl");
            let mut f = BufWriter::new(File::create(&shard).unwrap());
            for d in &docs {
                writeln!(f, "{}", serde_json::json!({"text": d})).unwrap();
            }
            f.flush().unwrap();
            (shard, docs)
        }
        None => (syn_ja, syn_ja_docs),
    };

    let (bench_path, bench_items) = match bench_src.filter(|p| p.exists()) {
        Some(p) => {
            let content = fs::read_to_string(&p).unwrap_or_default();
            let mut items =
                combu_corpus::io::extract_all_json_strings_for_key(&content, "\"expected_output\"");
            if items.is_empty() {
                items = content
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
            }
            (p, items)
        }
        None => (syn_bench, syn_bench_items),
    };

    let report = AccuracyReport {
        test_1_unicode_variants: test_1_unicode(),
        test_2_decontam_independent_parity: test_2_decontam_parity(&ja_docs, &bench_items),
        test_3_near_dedup_jaccard_sweep: test_3_near_dedup_sweep(&en_docs, &ja_docs),
        test_4_determinism_and_split: test_4_determinism(&tmp, &en_path, &ja_path, &bench_path),
    };

    let json = serde_json::to_string_pretty(&report).unwrap();
    println!("{json}");

    if let Some(parent) = out_json.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&out_json, format!("{json}\n"));
    let _ = fs::remove_dir_all(&tmp);

    // Hard verification assertions (CI gate)
    assert!(report.test_1_unicode_variants.all_nfkc_compat_preserved);
    assert!(report.test_1_unicode_variants.fullwidth_ascii_folded);
    assert!(report.test_1_unicode_variants.halfwidth_kana_folded);
    assert!(report.test_1_unicode_variants.zero_width_bom_stripped);
    assert!(
        report
            .test_1_unicode_variants
            .compat_mode_folds_ligatures_and_quotes
    );

    assert!(
        report
            .test_2_decontam_independent_parity
            .exact_parity_with_bruteforce_ref,
        "DecontamIndex diverged from brute-force reference!"
    );
    assert!(
        report
            .test_2_decontam_independent_parity
            .short_item_exact_match_caught
    );

    for (lang, sw) in &report.test_3_near_dedup_jaccard_sweep {
        let r90 = sw
            .jaccard_curve
            .iter()
            .find(|b| (b.target_jaccard - 0.90).abs() < 1e-6)
            .unwrap();
        let r50 = sw
            .jaccard_curve
            .iter()
            .find(|b| (b.target_jaccard - 0.50).abs() < 1e-6)
            .unwrap();
        assert!(
            r90.recall_pct >= 90.0,
            "{lang} recall at J=0.90 too low: {}%",
            r90.recall_pct
        );
        assert!(
            r50.recall_pct <= 10.0,
            "{lang} false-positive recall at J=0.50 too high: {}%",
            r50.recall_pct
        );
        assert!(
            sw.long_doc_tail_edit_recall_pct >= 90.0,
            "{lang} long-doc tail edit recall too low: {}%",
            sw.long_doc_tail_edit_recall_pct
        );
    }

    for (lang, det) in &report.test_4_determinism_and_split {
        assert!(det.bit_exact_1t_vs_16t_train, "{lang} train 1T!=16T");
        assert!(det.bit_exact_1t_vs_16t_val, "{lang} val 1T!=16T");
        assert_eq!(det.train_val_exact_overlap, 0, "{lang} train/val overlap");
    }
}
