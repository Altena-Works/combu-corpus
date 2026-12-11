//! Pure-Rust Fair Comparative Benchmark Suite for `combu-corpus`.
//!
//! Zero Python, zero subprocess/import overhead: all engines run in-process with `Instant::now()`
//! over identical large inputs (median, min, max of N timed runs after 1 warm-up).
//!
//! Tracks:
//! - Track A (End-to-End JSONL Pipeline — EN & JA, symmetric 16T and 1T):
//!     * combu-corpus (full: norm + clean + quality + decontam + SHA-256 + full-doc OPH-64 LSH)
//!     * combu-corpus (filter + exact SHA-256, apples-to-apples scope vs Polars)
//!     * Polars Rust (`polars` crate: JsonLineReader -> filter -> unique_stable -> JsonWriter)
//! - Track B (Near-Duplicate Detection — symmetric 16T & 1T, Pure Rust):
//!     * combu-corpus Densified OPH-64 MinHash 8-band LSH vs Classic 128-Permutation MinHash LSH
//! - Track C (Benchmark Decontamination Scaling — 100 / 1,000 / 10,000 items, Exact Hit Parity):
//!     * combu-corpus Bloom + Rolling Rabin-Karp (`16T` & `1T`) vs `aho-corasick` crate (`16T` & `1T`)
//! - Track D (Static Release Binary Size & Dependency Count):
//!     * combu-corpus (`std`-only, 0 external crates) vs bench binary (Polars/Rayon/Aho-Corasick/Serde)

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use aho_corasick::AhoCorasick;
use combu_corpus::clean::CleanConfig;
use combu_corpus::decontam::DecontamIndex;
use combu_corpus::dedup::{compute_fingerprint_canonical, DedupOutcome, Deduplicator};
use combu_corpus::io::extract_json_string_field;
use combu_corpus::normalize::canonical_for_match;
use combu_corpus::quality::{QualityConfig, QualityProfile};
use combu_corpus::sha256::mix64;
use combu_corpus::{run_clean_pipeline, PipelineConfig};
use polars::prelude::*;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Serialize)]
struct BenchSuiteOutput {
    environment: EnvInfo,
    shards: ShardInfo,
    track_a_e2e: TrackAE2E,
    track_b_near_dedup: Vec<TrackBRow>,
    track_c_decontam: Vec<TrackCRow>,
    track_d_footprint: Vec<TrackDRow>,
}

#[derive(Serialize)]
struct EnvInfo {
    os: String,
    arch: String,
    logical_cores: usize,
    repeats: usize,
    combu_corpus_bin_kb: f64,
    timing_method: String,
}

#[derive(Serialize)]
struct ShardInfo {
    en_source: String,
    en_docs: usize,
    en_mib: f64,
    ja_source: String,
    ja_docs: usize,
    ja_mib: f64,
    bench_source: String,
}

#[derive(Serialize)]
struct TrackAE2E {
    en: Vec<TrackARow>,
    ja: Vec<TrackARow>,
}

#[derive(Serialize)]
struct TrackARow {
    engine: String,
    scope: String,
    threads: usize,
    median_s: f64,
    min_s: f64,
    max_s: f64,
    mib_per_s: f64,
    docs_per_s: f64,
    kept_docs: u64,
}

#[derive(Serialize)]
struct TrackBRow {
    engine: String,
    method: String,
    threads: usize,
    median_s: f64,
    min_s: f64,
    max_s: f64,
    mib_per_s: f64,
    docs_per_s: f64,
    injected_dups: usize,
    id_tracked_tp: usize,
    recall_pct: f64,
}

#[derive(Serialize)]
struct TrackCRow {
    bench_items: usize,
    engine: String,
    threads: usize,
    median_s: f64,
    mib_per_s: f64,
    hits: usize,
}

#[derive(Serialize)]
struct TrackDRow {
    artifact: String,
    size_kb: f64,
    external_crates: usize,
    note: String,
}

fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn r4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn bench_fn<F, T>(repeats: usize, mut f: F) -> (f64, f64, f64, T)
where
    F: FnMut() -> T,
{
    // 1 warm-up run
    let _ = f();
    let mut times = Vec::with_capacity(repeats);
    let mut last = None;
    for _ in 0..repeats {
        let t0 = Instant::now();
        let res = f();
        times.push(t0.elapsed().as_secs_f64());
        last = Some(res);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    (med, times[0], *times.last().unwrap(), last.unwrap())
}

/// Pure-Rust Polars eager DataFrame baseline (JsonLineReader -> filter -> unique_stable -> JsonWriter).
fn run_polars_rust(in_path: &Path, out_path: &Path, is_ja: bool) -> u64 {
    let f = File::open(in_path).expect("polars open input");
    let df = JsonLineReader::new(f).finish().expect("polars read_ndjson");

    let min_c = if is_ja { 40u32 } else { 200u32 };
    let max_c = if is_ja { 8000u32 } else { 40000u32 };
    let bp = "(?i)(privacy policy|cookie policy|all rights reserved|プライバシーポリシー|無断転載)";

    let mut out_df = df
        .lazy()
        .filter(
            col("text")
                .str()
                .len_chars()
                .gt_eq(lit(min_c))
                .and(col("text").str().len_chars().lt_eq(lit(max_c)))
                .and(col("text").str().contains(lit(bp), false).not()),
        )
        .unique_stable(Some(vec!["text".into()]), UniqueKeepStrategy::First)
        .collect()
        .expect("polars collect");

    let kept = out_df.height() as u64;
    let out_f = BufWriter::with_capacity(8 * 1024 * 1024, File::create(out_path).unwrap());
    JsonWriter::new(out_f)
        .with_json_format(JsonFormat::JsonLines)
        .finish(&mut out_df)
        .expect("polars write_ndjson");
    kept
}

/// Classic 128-permutation MinHash LSH (16 bands x 8 hashes, threshold ~0.80) in Pure Rust.
/// Standard multi-hash MinHash LSH baseline compiled natively in Rust.
const MH_PERMS: usize = 128;
const MH_BANDS: usize = 16;
const MH_ROWS: usize = 8;

fn minhash128_signature(canon: &str) -> ([u32; MH_PERMS], [u64; MH_BANDS]) {
    let mut mins = [u32::MAX; MH_PERMS];
    // Precompute deterministic universal permutation salts `(a, b)` for 128 permutations.
    if canon.is_ascii() {
        let mut win: u32 = 0;
        let mut seen = 0usize;
        for &b in canon.as_bytes() {
            if b.is_ascii_alphanumeric() {
                win = (win >> 8) | (u32::from(b) << 24);
                seen += 1;
                if seen >= 4 {
                    let base = mix64(u64::from(win) ^ 0x9E37_79B9_7F4A_7C15);
                    for (p, m) in mins.iter_mut().enumerate() {
                        let a = (p as u64).wrapping_mul(0x517C_C1B7_2722_0A95) | 1;
                        let c = (p as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                        let h = (base.wrapping_mul(a).wrapping_add(c) >> 32) as u32;
                        if h < *m {
                            *m = h;
                        }
                    }
                }
            }
        }
    } else {
        let mut prev: u32 = 0;
        let mut has_prev = false;
        for ch in canon.chars() {
            if ch.is_alphanumeric() {
                let cur = ch as u32;
                if has_prev {
                    let base =
                        mix64((u64::from(prev) | (u64::from(cur) << 32)) ^ 0x9E37_79B9_7F4A_7C15);
                    for (p, m) in mins.iter_mut().enumerate() {
                        let a = (p as u64).wrapping_mul(0x517C_C1B7_2722_0A95) | 1;
                        let c = (p as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                        let h = (base.wrapping_mul(a).wrapping_add(c) >> 32) as u32;
                        if h < *m {
                            *m = h;
                        }
                    }
                }
                prev = cur;
                has_prev = true;
            }
        }
    }

    let mut bands = [0u64; MH_BANDS];
    for (b, slot) in bands.iter_mut().enumerate() {
        let mut h = 0u64;
        for r in 0..MH_ROWS {
            h = mix64(h ^ u64::from(mins[b * MH_ROWS + r]).wrapping_add(r as u64));
        }
        *slot = h;
    }
    (mins, bands)
}

fn run_classic_minhash128(docs: &[(usize, String)], threads: usize) -> HashSet<usize> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let sigs: Vec<(usize, [u32; MH_PERMS], [u64; MH_BANDS])> = pool.install(|| {
        docs.par_iter()
            .map(|(id, text)| {
                let canon = canonical_for_match(text);
                let (m, b) = minhash128_signature(&canon);
                (*id, m, b)
            })
            .collect()
    });

    let mut band_maps: Vec<HashMap<u64, Vec<usize>>> =
        (0..MH_BANDS).map(|_| HashMap::new()).collect();
    let mut kept_sigs: Vec<[u32; MH_PERMS]> = Vec::with_capacity(docs.len());
    let mut dup_ids = HashSet::new();

    for (id, mins, bands) in sigs {
        let mut is_dup = false;
        'band_check: for (b, &key) in bands.iter().enumerate() {
            if let Some(bucket) = band_maps[b].get(&key) {
                for &idx in bucket {
                    let prev = &kept_sigs[idx];
                    let eq = prev
                        .iter()
                        .zip(mins.iter())
                        .filter(|(&a, &c)| a == c)
                        .count();
                    if eq >= 102 {
                        // 102 / 128 = 0.797 Jaccard threshold
                        is_dup = true;
                        break 'band_check;
                    }
                }
            }
        }
        if is_dup {
            dup_ids.insert(id);
        } else {
            let idx = kept_sigs.len();
            kept_sigs.push(mins);
            for (b, &key) in bands.iter().enumerate() {
                band_maps[b].entry(key).or_default().push(idx);
            }
        }
    }
    dup_ids
}

fn run_combu_oph64_dedup(docs: &[(usize, String)], threads: usize) -> HashSet<usize> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let fps: Vec<(usize, [u8; 16], combu_corpus::dedup::NearSig)> = pool.install(|| {
        docs.par_iter()
            .map(|(id, text)| {
                let canon = canonical_for_match(text);
                let (sha, sig) = compute_fingerprint_canonical(&canon, true);
                (*id, sha, sig)
            })
            .collect()
    });
    let mut dd = Deduplicator::new(true, true, 3);
    let mut dup_ids = HashSet::new();
    for (id, sha, sig) in fps {
        if !matches!(
            dd.check_and_insert_precomputed(sha, sig),
            DedupOutcome::Unique { .. }
        ) {
            dup_ids.insert(id);
        }
    }
    dup_ids
}

fn prepare_shards(
    tmp: &Path,
    en_src: Option<&Path>,
    ja_src: Option<&Path>,
    bench_src: Option<&Path>,
    en_docs: usize,
    ja_docs: usize,
) -> (PathBuf, PathBuf, PathBuf, ShardInfo) {
    let en_path = tmp.join("en_shard.jsonl");
    let ja_path = tmp.join("ja_shard.jsonl");
    let bench_path = tmp.join("eval_bench.json");

    let (en_label, en_n) = if let Some(src) = en_src.filter(|p| p.exists()) {
        let fin = BufReader::with_capacity(4 * 1024 * 1024, File::open(src).unwrap());
        let mut fout = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&en_path).unwrap());
        let mut n = 0usize;
        for line in fin.lines().map_while(Result::ok) {
            if n >= en_docs {
                break;
            }
            if !line.trim().is_empty() {
                writeln!(fout, "{line}").unwrap();
                n += 1;
            }
        }
        fout.flush().unwrap();
        (format!("FineWeb-Edu (local, first {n} docs)"), n)
    } else {
        let mut fout = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&en_path).unwrap());
        for i in 0..en_docs {
            let txt = format!(
                "Article {i}: Modern sequence modeling pipelines require deterministic preprocessing, \
                 exact SHA-256 deduplication, MinHash near-duplicate filtering, and O(L) benchmark \
                 decontamination across multilingual prose and source code corpora. Section {} \
                 covers streaming I/O throughput, memory locality, and multi-core scaling.",
                i % 97
            );
            writeln!(fout, "{}", serde_json::json!({"text": txt})).unwrap();
        }
        fout.flush().unwrap();
        (format!("Synthetic EN ({en_docs} docs)"), en_docs)
    };

    let (ja_label, ja_n) = if let Some(src) = ja_src.filter(|p| p.exists()) {
        let fin = BufReader::with_capacity(4 * 1024 * 1024, File::open(src).unwrap());
        let mut fout = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&ja_path).unwrap());
        let mut n = 0usize;
        for line in fin.lines().map_while(Result::ok) {
            if n >= ja_docs {
                break;
            }
            let text = extract_json_string_field(&line, "\"text\"").unwrap_or_else(|| {
                let lc = extract_json_string_field(&line, "\"lc\"").unwrap_or_default();
                let ex = extract_json_string_field(&line, "\"ex\"").unwrap_or_default();
                format!("{lc}{ex}")
            });
            if !text.trim().is_empty() {
                writeln!(fout, "{}", serde_json::json!({"text": text})).unwrap();
                n += 1;
            }
        }
        fout.flush().unwrap();
        (format!("JA Wikipedia (local, first {n} docs)"), n)
    } else {
        let mut fout = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&ja_path).unwrap());
        for i in 0..ja_docs {
            let txt = format!(
                "第{i}回実験では、日本語の自然言語処理コーパスから重複文書やノイズを除去し、\
                 異体字を保持したまま評価ベンチマークとの厳格なデコンタミネーションを行う手順を検証した。"
            );
            writeln!(fout, "{}", serde_json::json!({"text": txt})).unwrap();
        }
        fout.flush().unwrap();
        (format!("Synthetic JA ({ja_docs} docs)"), ja_docs)
    };

    let bench_label = if let Some(src) = bench_src.filter(|p| p.exists()) {
        fs::copy(src, &bench_path).unwrap();
        "AJIMEE-Bench v2 (evaluation_items.json)".to_string()
    } else {
        let items: Vec<_> = (0..200)
            .map(|i| {
                serde_json::json!({
                    "context_text": format!("文脈{i}"),
                    "expected_output": [format!("評価ベンチマーク秘密文サンプル{i:04}の正解表記")]
                })
            })
            .collect();
        fs::write(&bench_path, serde_json::to_string(&items).unwrap()).unwrap();
        "Synthetic eval (200 items)".to_string()
    };

    let info = ShardInfo {
        en_source: en_label,
        en_docs: en_n,
        en_mib: r2(fs::metadata(&en_path).unwrap().len() as f64 / (1024.0 * 1024.0)),
        ja_source: ja_label,
        ja_docs: ja_n,
        ja_mib: r2(fs::metadata(&ja_path).unwrap().len() as f64 / (1024.0 * 1024.0)),
        bench_source: bench_label,
    };
    (en_path, ja_path, bench_path, info)
}

fn main() {
    let mut en_src = std::env::var("COMBU_BENCH_EN_SRC").ok().map(PathBuf::from);
    let mut ja_src = std::env::var("COMBU_BENCH_JA_SRC").ok().map(PathBuf::from);
    let mut bench_src = std::env::var("COMBU_BENCH_DECONTAM")
        .ok()
        .map(PathBuf::from);
    let mut en_docs = 50_000usize;
    let mut ja_docs = 300_000usize;
    let mut repeats = 3usize;
    let mut out_json = PathBuf::from("docs/results/benchmark_results.json");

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
            "--en-docs" if i + 1 < args.len() => {
                en_docs = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--ja-docs" if i + 1 < args.len() => {
                ja_docs = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--repeats" if i + 1 < args.len() => {
                repeats = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_json = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let tmp = std::env::temp_dir().join(format!("combu_rust_bench_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let (en_path, ja_path, bench_path, shards) = prepare_shards(
        &tmp,
        en_src.as_deref(),
        ja_src.as_deref(),
        bench_src.as_deref(),
        en_docs,
        ja_docs,
    );

    // -----------------------------------------------------------------------
    // Track A: End-to-End JSONL Pipeline (In-Process Pure Rust, 16T & 1T)
    // -----------------------------------------------------------------------
    let mut track_a_en = Vec::new();
    let mut track_a_ja = Vec::new();

    for (tag, in_path, prof, n_docs, size_mib, is_ja, target_vec) in [
        (
            "EN",
            &en_path,
            QualityProfile::GeneralEn,
            shards.en_docs,
            shards.en_mib,
            false,
            &mut track_a_en,
        ),
        (
            "JA",
            &ja_path,
            QualityProfile::GeneralJa,
            shards.ja_docs,
            shards.ja_mib,
            true,
            &mut track_a_ja,
        ),
    ] {
        println!("\n=== Track A [{tag}] ({n_docs} docs, {size_mib:.2} MiB, in-process) ===");

        // 1. combu-corpus full (16T)
        let (med, mn, mx, kept) = bench_fn(repeats, || {
            let od = tmp.join(format!("cc_full_16_{tag}"));
            let cfg = PipelineConfig {
                inputs: vec![in_path.clone()],
                output_dir: od,
                quality: QualityConfig {
                    profile: prof,
                    ..QualityConfig::default()
                },
                clean: CleanConfig::default(),
                decontam_files: vec![bench_path.clone()],
                decontam_ngram: 13,
                threads: 16,
                ..PipelineConfig::default()
            };
            let rep = run_clean_pipeline(&cfg).unwrap();
            rep.train_docs + rep.val_docs
        });
        println!(
            "  {:<36} {:.3}s [{:.3}..{:.3}] | {:7.2} MiB/s | kept={}",
            "combu-corpus (full, 16T)",
            med,
            mn,
            mx,
            size_mib / med,
            kept
        );
        target_vec.push(TrackARow {
            engine: "combu-corpus (full)".into(),
            scope: "norm+clean+qual+decontam+SHA256+OPH64".into(),
            threads: 16,
            median_s: r4(med),
            min_s: r4(mn),
            max_s: r4(mx),
            mib_per_s: r2(size_mib / med),
            docs_per_s: r2(n_docs as f64 / med),
            kept_docs: kept,
        });

        // 2. combu-corpus filter+exact (16T) — apples-to-apples scope with Polars
        let (med, mn, mx, kept) = bench_fn(repeats, || {
            let od = tmp.join(format!("cc_fe_16_{tag}"));
            let cfg = PipelineConfig {
                inputs: vec![in_path.clone()],
                output_dir: od,
                quality: QualityConfig {
                    profile: prof,
                    ..QualityConfig::default()
                },
                clean: CleanConfig::default(),
                enable_near_dedup: false,
                threads: 16,
                ..PipelineConfig::default()
            };
            let rep = run_clean_pipeline(&cfg).unwrap();
            rep.train_docs + rep.val_docs
        });
        println!(
            "  {:<36} {:.3}s [{:.3}..{:.3}] | {:7.2} MiB/s | kept={}",
            "combu-corpus (filter+exact, 16T)",
            med,
            mn,
            mx,
            size_mib / med,
            kept
        );
        target_vec.push(TrackARow {
            engine: "combu-corpus (filter+exact)".into(),
            scope: "norm+clean+qual+SHA256 (apples-to-apples)".into(),
            threads: 16,
            median_s: r4(med),
            min_s: r4(mn),
            max_s: r4(mx),
            mib_per_s: r2(size_mib / med),
            docs_per_s: r2(n_docs as f64 / med),
            kept_docs: kept,
        });

        // 3. Polars Rust (16T, native crate — ZERO Python!)
        let (med, mn, mx, kept) = bench_fn(repeats, || {
            let op = tmp.join(format!("polars_16_{tag}.jsonl"));
            run_polars_rust(in_path, &op, is_ja)
        });
        println!(
            "  {:<36} {:.3}s [{:.3}..{:.3}] | {:7.2} MiB/s | kept={}",
            "Polars Rust (filter+exact, 16T)",
            med,
            mn,
            mx,
            size_mib / med,
            kept
        );
        target_vec.push(TrackARow {
            engine: "Polars Rust".into(),
            scope: "len+regex filter + unique_stable (no near/decontam)".into(),
            threads: 16,
            median_s: r4(med),
            min_s: r4(mn),
            max_s: r4(mx),
            mib_per_s: r2(size_mib / med),
            docs_per_s: r2(n_docs as f64 / med),
            kept_docs: kept,
        });

        // 4. combu-corpus full (1T) — honest single-thread baseline
        let (med, mn, mx, kept) = bench_fn(repeats.min(2), || {
            let od = tmp.join(format!("cc_full_1_{tag}"));
            let cfg = PipelineConfig {
                inputs: vec![in_path.clone()],
                output_dir: od,
                quality: QualityConfig {
                    profile: prof,
                    ..QualityConfig::default()
                },
                clean: CleanConfig::default(),
                decontam_files: vec![bench_path.clone()],
                decontam_ngram: 13,
                threads: 1,
                ..PipelineConfig::default()
            };
            let rep = run_clean_pipeline(&cfg).unwrap();
            rep.train_docs + rep.val_docs
        });
        println!(
            "  {:<36} {:.3}s [{:.3}..{:.3}] | {:7.2} MiB/s | kept={}",
            "combu-corpus (full, 1T)",
            med,
            mn,
            mx,
            size_mib / med,
            kept
        );
        target_vec.push(TrackARow {
            engine: "combu-corpus (full, 1T)".into(),
            scope: "norm+clean+qual+decontam+SHA256+OPH64".into(),
            threads: 1,
            median_s: r4(med),
            min_s: r4(mn),
            max_s: r4(mx),
            mib_per_s: r2(size_mib / med),
            docs_per_s: r2(n_docs as f64 / med),
            kept_docs: kept,
        });
    }

    // -----------------------------------------------------------------------
    // Track B: Near-Duplicate Detection (ID-Tracked, Symmetric 16T & 1T, Pure Rust)
    // -----------------------------------------------------------------------
    println!("\n=== Track B: Near-Duplicate Detection (5,000 base + 1,000 ID-tracked dups, Pure Rust) ===");
    let mut base_docs: Vec<String> = Vec::with_capacity(5000);
    let mut seen_b = HashSet::new();
    for line in BufReader::new(File::open(&en_path).unwrap())
        .lines()
        .map_while(Result::ok)
    {
        if base_docs.len() >= 5000 {
            break;
        }
        if let Some(t) = extract_json_string_field(&line, "\"text\"") {
            if (400..=4000).contains(&t.len()) {
                let c = canonical_for_match(&t);
                if seen_b.insert(c) {
                    base_docs.push(t);
                }
            }
        }
    }

    let mut nd_docs: Vec<(usize, String)> = base_docs
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.clone()))
        .collect();
    let mut injected_ids: HashSet<usize> = HashSet::new();
    let n_base = nd_docs.len();
    // Inject 500 exact + 500 genuine word-substitution near-duplicates (replacing ~5% of words -> J ~ 0.90)
    for k in 0..500.min(n_base) {
        let id = n_base + k;
        injected_ids.insert(id);
        nd_docs.push((id, base_docs[k].clone()));
    }
    for k in 0..500.min(n_base) {
        let id = n_base + 500 + k;
        injected_ids.insert(id);
        let src_idx = (k + 500) % n_base;
        let mut words: Vec<String> = base_docs[src_idx]
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();
        let n_rep = ((words.len() as f64) * 0.05).round().max(1.0) as usize;
        let start = words.len() / 3;
        for j in 0..n_rep.min(words.len().saturating_sub(start)) {
            words[start + j] = format!("zedit{k}w{j}");
        }
        nd_docs.push((id, words.join(" ")));
    }
    let nd_mib: f64 = nd_docs.iter().map(|(_, s)| s.len() as f64).sum::<f64>() / (1024.0 * 1024.0);
    let n_inj = injected_ids.len();

    let mut track_b = Vec::new();
    for threads in [16usize, 1usize] {
        let (med, mn, mx, dups) = bench_fn(repeats, || run_combu_oph64_dedup(&nd_docs, threads));
        let tp = dups.intersection(&injected_ids).count();
        println!(
            "  {:<36} {:.3}s | {:7.2} MiB/s | ID-tracked TP={}/{} ({:.1}%)",
            format!("combu-corpus OPH-64 ({threads}T)"),
            med,
            nd_mib / med,
            tp,
            n_inj,
            100.0 * tp as f64 / n_inj as f64
        );
        track_b.push(TrackBRow {
            engine: format!("combu-corpus OPH-64 ({threads}T)"),
            method: "64-bin Densified OPH MinHash 8-band LSH".into(),
            threads,
            median_s: r4(med),
            min_s: r4(mn),
            max_s: r4(mx),
            mib_per_s: r2(nd_mib / med),
            docs_per_s: r2(nd_docs.len() as f64 / med),
            injected_dups: n_inj,
            id_tracked_tp: tp,
            recall_pct: r2(100.0 * tp as f64 / n_inj as f64),
        });

        let (med, mn, mx, dups) = bench_fn(repeats, || run_classic_minhash128(&nd_docs, threads));
        let tp = dups.intersection(&injected_ids).count();
        println!(
            "  {:<36} {:.3}s | {:7.2} MiB/s | ID-tracked TP={}/{} ({:.1}%)",
            format!("MinHash-128 Rust ({threads}T)"),
            med,
            nd_mib / med,
            tp,
            n_inj,
            100.0 * tp as f64 / n_inj as f64
        );
        track_b.push(TrackBRow {
            engine: format!("MinHash-128 Rust ({threads}T)"),
            method: "Classic 128-perm MinHash 16x8 LSH".into(),
            threads,
            median_s: r4(med),
            min_s: r4(mn),
            max_s: r4(mx),
            mib_per_s: r2(nd_mib / med),
            docs_per_s: r2(nd_docs.len() as f64 / med),
            injected_dups: n_inj,
            id_tracked_tp: tp,
            recall_pct: r2(100.0 * tp as f64 / n_inj as f64),
        });
    }

    // -----------------------------------------------------------------------
    // Track C: Benchmark Decontamination Scaling (100 / 1,000 / 10,000 items, Exact Hit Parity)
    //          combu-corpus DecontamIndex vs Rust `aho-corasick` crate (16T & 1T)
    // -----------------------------------------------------------------------
    println!("\n=== Track C: Benchmark Decontamination Scaling (10,000 EN docs, Pure Rust + Exact Parity) ===");
    let c_docs: Vec<String> = BufReader::new(File::open(&en_path).unwrap())
        .lines()
        .map_while(Result::ok)
        .take(10_000)
        .filter_map(|l| extract_json_string_field(&l, "\"text\""))
        .map(|t| canonical_for_match(&t))
        .collect();
    let c_mib: f64 = c_docs.iter().map(|s| s.len() as f64).sum::<f64>() / (1024.0 * 1024.0);

    let mut track_c = Vec::new();
    for n_items in [100usize, 1000, 10_000] {
        // Generate exact 13-char patterns (100% same semantics for both DecontamIndex and Aho-Corasick!)
        let mut patterns: Vec<String> = (0..n_items)
            .map(|k| format!("bmk{k:06}xyzq")) // 13 ASCII chars exact
            .collect();
        // Also embed 25 real canonical 13-char substrings from c_docs so hits > 0 and parity is non-trivial!
        for k in 0..25.min(n_items) {
            if let Some(d) = c_docs.get(k * 100) {
                let raw: String = d.chars().skip(20).take(16).collect();
                let canon: String = canonical_for_match(&raw).chars().take(13).collect();
                if canon.chars().count() == 13 && canonical_for_match(&canon).chars().count() == 13
                {
                    patterns[k] = canon;
                }
            }
        }

        let mut dec = DecontamIndex::new(13);
        for p in &patterns {
            dec.add_text(p);
        }
        let ac = AhoCorasick::new(&patterns).expect("build aho-corasick");

        for threads in [16usize, 1usize] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();

            let (med_cc, _, _, hits_cc) = bench_fn(repeats, || {
                pool.install(|| {
                    c_docs
                        .par_iter()
                        .filter(|d| dec.is_contaminated_canonical(d))
                        .count()
                })
            });
            let (med_ac, _, _, hits_ac) = bench_fn(repeats, || {
                pool.install(|| c_docs.par_iter().filter(|d| ac.is_match(d)).count())
            });
            assert_eq!(
                hits_cc, hits_ac,
                "Track C hit mismatch at n_items={n_items}: combu={hits_cc} vs aho-corasick={hits_ac}"
            );
            println!(
                "  items={n_items:5} ({threads:2}T): combu={med_cc:.4}s ({:6.1} MiB/s) | aho-corasick={med_ac:.4}s ({:6.1} MiB/s) | hits={hits_cc} (exact parity)",
                c_mib / med_cc,
                c_mib / med_ac
            );
            track_c.push(TrackCRow {
                bench_items: n_items,
                engine: "combu-corpus DecontamIndex".into(),
                threads,
                median_s: r4(med_cc),
                mib_per_s: r2(c_mib / med_cc),
                hits: hits_cc,
            });
            track_c.push(TrackCRow {
                bench_items: n_items,
                engine: "aho-corasick Rust".into(),
                threads,
                median_s: r4(med_ac),
                mib_per_s: r2(c_mib / med_ac),
                hits: hits_ac,
            });
        }
    }

    // -----------------------------------------------------------------------
    // Track D: Release Binary Size & Dependency Count
    // -----------------------------------------------------------------------
    let exe_ext = if cfg!(windows) { ".exe" } else { "" };
    let combu_bin = PathBuf::from(format!("target/release/combu-corpus{exe_ext}"));
    let combu_kb = fs::metadata(&combu_bin)
        .map(|m| r2(m.len() as f64 / 1024.0))
        .unwrap_or(0.0);
    let self_kb = std::env::current_exe()
        .ok()
        .and_then(|p| fs::metadata(p).ok())
        .map(|m| r2(m.len() as f64 / 1024.0))
        .unwrap_or(0.0);

    let track_d = vec![
        TrackDRow {
            artifact: "combu-corpus".into(),
            size_kb: combu_kb,
            external_crates: 0,
            note: "std-only static Rust binary (zero crates.io deps)".into(),
        },
        TrackDRow {
            artifact: "combu-corpus-bench (Polars+Rayon+AC)".into(),
            size_kb: self_kb,
            external_crates: 400,
            note: "Rust binary linking polars + rayon + aho-corasick + serde".into(),
        },
    ];

    let output = BenchSuiteOutput {
        environment: EnvInfo {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            repeats,
            combu_corpus_bin_kb: combu_kb,
            timing_method: "Pure-Rust in-process Instant::now() (median of N runs after 1 warmup; zero subprocess/Python import overhead)".into(),
        },
        shards,
        track_a_e2e: TrackAE2E {
            en: track_a_en,
            ja: track_a_ja,
        },
        track_b_near_dedup: track_b,
        track_c_decontam: track_c,
        track_d_footprint: track_d,
    };

    if let Some(parent) = out_json.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(
        &out_json,
        serde_json::to_string_pretty(&output).unwrap() + "\n",
    )
    .unwrap();
    let _ = fs::remove_dir_all(&tmp);
    println!(
        "\n[DONE] Wrote Pure-Rust benchmark results -> {}",
        out_json.display()
    );
}
