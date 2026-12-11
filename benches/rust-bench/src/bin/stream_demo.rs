//! Raw-data ingestion demo & side-by-side comparator for `combu-corpus` and `Polars 0.46` Rust.
//!
//! Reads raw data from the fixed file `stream_demo_raw.jsonl` located next to the executable
//! (falling back to built-in 3,000-doc / ~830k-char synthetic data if absent), logs progress to
//! `stdout` every 1,000 characters, writes cleaned output to a temporary file, and automatically
//! deletes all generated output files on exit.
//!
//! Usage:
//!   stream_demo [--engine combu-corpus|combu-corpus-fast|polars|all]

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use combu_corpus::clean::{clean_text, CleanConfig};
use combu_corpus::decontam::DecontamIndex;
use combu_corpus::dedup::{compute_fingerprint_canonical, DedupOutcome, Deduplicator};
use combu_corpus::io::extract_json_string_field;
use combu_corpus::normalize::{canonical_for_match, normalize_text, NormMode};
use combu_corpus::quality::{check_quality, QualityConfig, QualityProfile};
use polars::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum EngineKind {
    CombuFull,
    CombuFast,
    Polars,
    All,
}

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum LangKind {
    Mixed,
    Ja,
    En,
}

struct Summary {
    engine: &'static str,
    docs: usize,
    total_chars: usize,
    kept: usize,
    dropped: usize,
    elapsed_s: f64,
}

/// Automatically removes all files generated during a run when dropped (normal exit or panic).
struct AutoCleanupGuard {
    paths: Vec<PathBuf>,
}

impl AutoCleanupGuard {
    fn new() -> Self {
        Self { paths: Vec::new() }
    }

    fn track(&mut self, path: PathBuf) {
        if !self.paths.contains(&path) {
            self.paths.push(path);
        }
    }

    fn make_temp_output(&mut self, tag: &str) -> PathBuf {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("stream_demo_{tag}_{pid}_{nanos}.jsonl"));
        self.track(path.clone());
        path
    }
}

impl Drop for AutoCleanupGuard {
    fn drop(&mut self) {
        let mut removed = 0usize;
        for p in &self.paths {
            if p.exists() {
                let res = if p.is_dir() {
                    fs::remove_dir_all(p)
                } else {
                    fs::remove_file(p)
                };
                if res.is_ok() {
                    removed += 1;
                }
            }
        }
        if removed > 0 {
            println!("[cleanup] auto-deleted {removed} generated file(s).");
        }
    }
}

fn generate_dummy_raw_docs(n_docs: usize, lang: LangKind) -> Vec<String> {
    let en_words = [
        "distributed", "streaming", "corpus", "pipeline", "deterministic", "normalization",
        "deduplication", "decontamination", "benchmark", "throughput", "memory", "locality",
        "language", "modeling", "training", "dataset", "quality", "filtering", "unicode",
        "software", "engineering", "compiler", "runtime", "architecture", "system", "research",
        "analysis", "evaluation", "precision", "recall", "latency", "efficiency",
    ];
    let ja_clauses = [
        "日本語コーパスの前処理では異体字の髙や﨑を保持することが重要です。",
        "半角ｶﾀｶﾅと全角ＡＢＣを安全に正規化して表記揺れを整えます。",
        "重複文書やノイズを高速に除去し学習データの品質を高めます。",
        "評価ベンチマークの混入を完全に防ぐデコンタミネーションを実行します。",
        "決定論的な処理によりマルチスレッド実行でも完全一致を保証します。",
        "大規模テキストから自然な文章だけを抽出して学習用データセットを構築します。",
        "軽量な単一バイナリでオフライン環境でも安定して動作します。",
        "英語と日本語の混在コーパスを単一コマンドで一貫処理できます。",
    ];

    let mut out: Vec<String> = Vec::with_capacity(n_docs);
    for i in 0..n_docs {
        // Inject realistic noise / duplicates / leaks so filtering is visible
        if i > 10 && i % 25 == 0 {
            // Exact duplicate of an earlier doc
            out.push(out[i - 10].clone());
            continue;
        }
        if i > 12 && i % 30 == 0 {
            // Boilerplate noise
            out.push("Privacy Policy | All Rights Reserved | Cookie Policy".to_string());
            continue;
        }
        if i > 15 && i % 40 == 0 {
            // Near-duplicate (minor tail edit)
            out.push(format!("{} (updated note {i})", out[i - 12]));
            continue;
        }
        if i > 5 && i % 50 == 0 {
            // Benchmark leak sample
            out.push(format!(
                "前置き文脈に加えて、これは評価用ベンチマークの秘密テスト文サンプルです。補足番号{i}。"
            ));
            continue;
        }

        let is_ja = match lang {
            LangKind::Ja => true,
            LangKind::En => false,
            LangKind::Mixed => i % 2 == 0,
        };
        let mut h = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1337);
        if is_ja {
            let mut s = format!("第{i}回テスト記録：");
            for _ in 0..5 {
                h ^= h >> 12;
                h ^= h << 25;
                h ^= h >> 27;
                let idx = ((h.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 59) as usize)
                    % ja_clauses.len();
                s.push_str(ja_clauses[idx]);
            }
            out.push(s);
        } else {
            let mut s = format!("Document {i}: ");
            for j in 0..38 {
                h ^= h >> 12;
                h ^= h << 25;
                h ^= h >> 27;
                let idx = ((h.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 59) as usize)
                    % en_words.len();
                if j > 0 {
                    s.push(' ');
                }
                s.push_str(en_words[idx]);
            }
            s.push('.');
            out.push(s);
        }
    }
    out
}

fn fixed_input_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("stream_demo_raw.jsonl")))
        .unwrap_or_else(|| PathBuf::from(r"D:\stream_demo_raw.jsonl"))
}

fn load_raw_docs(path: &PathBuf) -> io::Result<Vec<String>> {
    let reader = BufReader::new(File::open(path)?);
    let mut docs = Vec::new();
    for line in reader.lines() {
        let l = line?;
        let trimmed = l.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('{') {
            if let Some(t) = extract_json_string_field(trimmed, "\"text\"") {
                docs.push(t);
            } else {
                docs.push(trimmed.to_string());
            }
        } else {
            docs.push(trimmed.to_string());
        }
    }
    Ok(docs)
}

fn ensure_fixed_raw_file(path: &PathBuf, n_docs: usize) -> io::Result<Vec<String>> {
    if path.exists() {
        return load_raw_docs(path);
    }
    let docs = generate_dummy_raw_docs(n_docs, LangKind::Mixed);
    if let Ok(file) = File::create(path) {
        let mut w = BufWriter::new(file);
        for d in &docs {
            let _ = writeln!(w, "{}", serde_json::json!({"text": d}));
        }
        let _ = w.flush();
    }
    Ok(docs)
}

fn run_combu_demo(
    docs: &[String],
    full_mode: bool,
    log_every_chars: usize,
    out_path: Option<&PathBuf>,
) -> Summary {
    let engine_name = if full_mode {
        "combu-corpus"
    } else {
        "combu-corpus-fast"
    };
    let mut decontam = DecontamIndex::new(13);
    if full_mode {
        decontam.add_text("これは評価用ベンチマークの秘密テスト文サンプルです。");
    }
    let clean_cfg = CleanConfig::default();
    let qual_cfg = QualityConfig {
        profile: QualityProfile::Auto,
        ..QualityConfig::default()
    };
    let mut dedup = Deduplicator::new(true, full_mode, 3);
    let mut writer = out_path.map(|p| BufWriter::new(File::create(p).expect("create output")));

    let stdout = io::stdout();
    let mut out_lock = stdout.lock();
    let t0 = Instant::now();
    let mut total_chars = 0usize;
    let mut next_log = log_every_chars;
    let mut kept = 0usize;
    let mut dropped = 0usize;

    for (idx, raw) in docs.iter().enumerate() {
        total_chars += raw.chars().count();

        let norm = normalize_text(raw, NormMode::Safe);
        let cleaned = clean_text(&norm, &clean_cfg);
        let is_kept = if check_quality(&cleaned, &qual_cfg).is_err() {
            false
        } else {
            let canon = canonical_for_match(&cleaned);
            if full_mode && decontam.is_contaminated_canonical(&canon) {
                false
            } else {
                let (sha, sig) = compute_fingerprint_canonical(&canon, full_mode);
                matches!(
                    dedup.check_and_insert_precomputed(sha, sig),
                    DedupOutcome::Unique { .. }
                )
            }
        };

        if is_kept {
            kept += 1;
            if let Some(ref mut w) = writer {
                let _ = writeln!(w, "{}", serde_json::json!({"text": cleaned}));
            }
        } else {
            dropped += 1;
        }

        while total_chars >= next_log {
            let sec = t0.elapsed().as_secs_f64().max(1e-9);
            let mchars_s = (total_chars as f64 / 1e6) / sec;
            let _ = writeln!(
                out_lock,
                "[{engine_name:<17}] chars={total_chars:>8} docs={:>5} kept={kept:>5} dropped={dropped:>4} elapsed={sec:.4}s rate={mchars_s:.2}M chars/s",
                idx + 1
            );
            let _ = out_lock.flush();
            next_log += log_every_chars;
        }
    }

    if let Some(ref mut w) = writer {
        let _ = w.flush();
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let _ = writeln!(
        out_lock,
        "[{engine_name:<17}] DONE chars={total_chars} docs={} kept={kept} dropped={dropped} elapsed={elapsed_s:.4}s rate={:.2}M chars/s",
        docs.len(),
        (total_chars as f64 / 1e6) / elapsed_s
    );
    let _ = out_lock.flush();

    Summary {
        engine: engine_name,
        docs: docs.len(),
        total_chars,
        kept,
        dropped,
        elapsed_s,
    }
}

fn run_polars_demo(
    docs: &[String],
    log_every_chars: usize,
    out_path: Option<&PathBuf>,
) -> Summary {
    let engine_name = "polars-rust";
    let bp = "(?i)(privacy policy|cookie policy|all rights reserved|プライバシーポリシー|無断転載)";
    let mut writer = out_path.map(|p| BufWriter::new(File::create(p).expect("create output")));

    let stdout = io::stdout();
    let mut out_lock = stdout.lock();
    let t0 = Instant::now();
    let mut total_chars = 0usize;
    let mut next_log = log_every_chars;
    let mut kept = 0usize;
    let mut dropped = 0usize;
    let mut global_seen: HashSet<String> = HashSet::new();

    // Stream documents in micro-batches flushed at every `log_every_chars` boundary so Polars
    // executes its real DataFrame filter + unique_stable and logs to stdout every 1,000 chars.
    let mut batch: Vec<&str> = Vec::with_capacity(64);
    let mut flush_polars_batch = |batch: &mut Vec<&str>,
                                  docs_done: usize,
                                  total_chars: usize,
                                  kept: &mut usize,
                                  dropped: &mut usize,
                                  next_log: &mut usize| {
        if batch.is_empty() {
            return;
        }
        let batch_len = batch.len();
        let s = Series::new("text".into(), batch.as_slice());
        let df = DataFrame::new(vec![s.into()]).expect("polars df");
        let out_df = df
            .lazy()
            .filter(
                col("text")
                    .str()
                    .len_chars()
                    .gt_eq(lit(40u32))
                    .and(col("text").str().len_chars().lt_eq(lit(40_000u32)))
                    .and(col("text").str().contains(lit(bp), false).not()),
            )
            .unique_stable(Some(vec!["text".into()]), UniqueKeepStrategy::First)
            .collect()
            .expect("polars collect");

        let mut batch_kept = 0usize;
        if let Ok(ca) = out_df.column("text").and_then(|c| c.str()) {
            for val in ca.into_iter().flatten() {
                if global_seen.insert(val.to_string()) {
                    batch_kept += 1;
                    if let Some(ref mut w) = writer {
                        let _ = writeln!(w, "{}", serde_json::json!({"text": val}));
                    }
                }
            }
        }
        *kept += batch_kept;
        *dropped += batch_len - batch_kept;
        batch.clear();

        while total_chars >= *next_log {
            let sec = t0.elapsed().as_secs_f64().max(1e-9);
            let mchars_s = (total_chars as f64 / 1e6) / sec;
            let _ = writeln!(
                out_lock,
                "[{engine_name:<17}] chars={total_chars:>8} docs={docs_done:>5} kept={:>5} dropped={:>4} elapsed={sec:.4}s rate={mchars_s:.2}M chars/s",
                *kept, *dropped
            );
            let _ = out_lock.flush();
            *next_log += log_every_chars;
        }
    };

    for (idx, raw) in docs.iter().enumerate() {
        total_chars += raw.chars().count();
        batch.push(raw.as_str());
        if total_chars >= next_log {
            flush_polars_batch(
                &mut batch,
                idx + 1,
                total_chars,
                &mut kept,
                &mut dropped,
                &mut next_log,
            );
        }
    }
    flush_polars_batch(
        &mut batch,
        docs.len(),
        total_chars,
        &mut kept,
        &mut dropped,
        &mut next_log,
    );

    if let Some(ref mut w) = writer {
        let _ = w.flush();
    }
    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let _ = writeln!(
        out_lock,
        "[{engine_name:<17}] DONE chars={total_chars} docs={} kept={kept} dropped={dropped} elapsed={elapsed_s:.4}s rate={:.2}M chars/s",
        docs.len(),
        (total_chars as f64 / 1e6) / elapsed_s
    );
    let _ = out_lock.flush();

    Summary {
        engine: engine_name,
        docs: docs.len(),
        total_chars,
        kept,
        dropped,
        elapsed_s,
    }
}

fn parse_engine(s: &str) -> Option<EngineKind> {
    match s {
        "combu-corpus" | "combu" => Some(EngineKind::CombuFull),
        "combu-corpus-fast" | "combu-fast" => Some(EngineKind::CombuFast),
        "polars" | "polars-rust" => Some(EngineKind::Polars),
        "all" => Some(EngineKind::All),
        _ => None,
    }
}

fn main() {
    const DEFAULT_DOCS: usize = 3000;
    const LOG_EVERY_CHARS: usize = 1000;

    let args: Vec<String> = std::env::args().collect();
    let mut engine = EngineKind::All;
    let mut cleanup = AutoCleanupGuard::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--engine" if i + 1 < args.len() => {
                match parse_engine(&args[i + 1]) {
                    Some(e) => engine = e,
                    None => {
                        eprintln!(
                            "Unknown --engine: {} (expected combu-corpus|combu-corpus-fast|polars|all)",
                            args[i + 1]
                        );
                        std::process::exit(2);
                    }
                }
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: stream_demo [--engine combu-corpus|combu-corpus-fast|polars|all]\n\
                     Input: {} (fixed)\n\
                     Note: Generated output files are automatically deleted on exit.",
                    fixed_input_path().display()
                );
                return;
            }
            other => {
                if let Some(e) = parse_engine(other) {
                    engine = e;
                    i += 1;
                } else {
                    eprintln!(
                        "Unknown argument: {other}\nUsage: stream_demo [--engine combu-corpus|combu-corpus-fast|polars|all]"
                    );
                    std::process::exit(2);
                }
            }
        }
    }

    let input_path = fixed_input_path();
    let docs = ensure_fixed_raw_file(&input_path, DEFAULT_DOCS)
        .unwrap_or_else(|_| generate_dummy_raw_docs(DEFAULT_DOCS, LangKind::Mixed));
    let total_raw_chars: usize = docs.iter().map(|d| d.chars().count()).sum();
    println!(
        "=== stream_demo: input={} docs={} total_chars={} log_every={} chars ===",
        input_path.display(),
        docs.len(),
        total_raw_chars,
        LOG_EVERY_CHARS
    );

    let mut summaries = Vec::new();
    match engine {
        EngineKind::CombuFull => {
            let p = cleanup.make_temp_output("combu");
            summaries.push(run_combu_demo(&docs, true, LOG_EVERY_CHARS, Some(&p)));
        }
        EngineKind::CombuFast => {
            let p = cleanup.make_temp_output("combu_fast");
            summaries.push(run_combu_demo(&docs, false, LOG_EVERY_CHARS, Some(&p)));
        }
        EngineKind::Polars => {
            let p = cleanup.make_temp_output("polars");
            summaries.push(run_polars_demo(&docs, LOG_EVERY_CHARS, Some(&p)));
        }
        EngineKind::All => {
            let p1 = cleanup.make_temp_output("combu");
            let p2 = cleanup.make_temp_output("combu_fast");
            let p3 = cleanup.make_temp_output("polars");
            summaries.push(run_combu_demo(&docs, true, LOG_EVERY_CHARS, Some(&p1)));
            summaries.push(run_combu_demo(&docs, false, LOG_EVERY_CHARS, Some(&p2)));
            summaries.push(run_polars_demo(&docs, LOG_EVERY_CHARS, Some(&p3)));
        }
    }

    if summaries.len() > 1 {
        println!("\n=== Summary ===");
        for s in &summaries {
            println!(
                "  {:<18} | docs={:>5} chars={:>8} kept={:>5} dropped={:>4} | elapsed={:.4}s | {:.2}M chars/s",
                s.engine,
                s.docs,
                s.total_chars,
                s.kept,
                s.dropped,
                s.elapsed_s,
                (s.total_chars as f64 / 1e6) / s.elapsed_s
            );
        }
    }
}
