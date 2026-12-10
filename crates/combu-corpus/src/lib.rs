//! `combu-corpus` — Zero-dependency (std-only) Pure-Rust corpus preprocessing pipeline
//! sitting directly between raw `.txt`/`.jsonl` sources and `combu-tokenizer` (`ctok train` /
//! `pack_corpus_ctok`) & `taimatsu`.
//!
//! Pipeline stages:
//! 1. Streaming `.txt` / `.jsonl` ingestion (`lines` / `paragraphs` / `whole` + optional IME sentence split)
//! 2. Unicode normalization (`raw` / `safe` [preserves `Combu-Glyph` CJK variants] / `compat`)
//! 3. Structural cleaning (HTML, EN/JA boilerplate, Wikipedia markup, optional URL/PII redaction)
//! 4. Domain-aware quality gates (`auto` / `general-en` / `general-ja` / `combu-ime-ja` / `code`)
//! 5. O(L) benchmark n-gram & exact-string decontamination (`.txt` / `.tsv` / `.jsonl` / AJIMEE `.json`)
//! 6. Exact SHA-256 + 64-bit SimHash 4-band LSH near-duplicate removal (exact Hamming <= 3)
//! 7. Deterministic post-dedup Train / Val splitting, optional paragraph grouping, and manifest output

pub mod clean;
pub mod decontam;
pub mod dedup;
pub mod io;
pub mod normalize;
pub mod quality;
pub mod sha256;
pub mod split;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use crate::clean::{clean_text, CleanConfig};
use crate::decontam::DecontamIndex;
use crate::dedup::{compute_fingerprint, DedupOutcome, Deduplicator};
use crate::io::{
    collect_input_files, split_ja_sentences_with_context, stream_documents, write_json_escaped,
    write_jsonl_record, TxtSplitMode,
};
use crate::normalize::{normalize_text, NormMode};
use crate::quality::{analyze_chars, check_quality, detect_lang, QualityConfig};
use crate::split::is_val_doc;

/// End-to-end configuration for [`run_clean_pipeline`].
#[derive(Clone, Debug)]
pub struct PipelineConfig {
    pub inputs: Vec<PathBuf>,
    pub output_dir: PathBuf,
    pub json_field: String,
    pub join_lc_ex: bool,
    pub txt_split: TxtSplitMode,
    pub norm_mode: NormMode,
    pub clean: CleanConfig,
    pub quality: QualityConfig,
    pub enable_exact_dedup: bool,
    pub enable_near_dedup: bool,
    pub simhash_max_hamming: u32,
    pub decontam_files: Vec<PathBuf>,
    pub decontam_ngram: usize,
    pub val_ratio: f64,
    pub max_val_docs: Option<u64>,
    pub max_input_docs: Option<u64>,
    /// Optional paragraph grouping threshold (chars) for short-sentence LLM pretraining.
    pub group_chars: Option<usize>,
    /// Optional Combu IME mode: split into Japanese sentences with rolling `left_context`.
    pub split_sentences_lc: Option<usize>,
    pub source_label: Option<String>,
    /// Worker thread count for parallel normalize/clean/quality/decontam/fingerprint (`1` = serial).
    pub threads: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            inputs: Vec::new(),
            output_dir: PathBuf::from("clean_out"),
            json_field: "text".to_string(),
            join_lc_ex: false,
            txt_split: TxtSplitMode::Lines,
            norm_mode: NormMode::Safe,
            clean: CleanConfig::default(),
            quality: QualityConfig::default(),
            enable_exact_dedup: true,
            enable_near_dedup: true,
            simhash_max_hamming: 3,
            decontam_files: Vec::new(),
            decontam_ngram: 13,
            val_ratio: 0.01,
            max_val_docs: Some(2000),
            max_input_docs: None,
            group_chars: None,
            split_sentences_lc: None,
            source_label: None,
            threads: 1,
        }
    }
}

/// Summary statistics emitted by [`run_clean_pipeline`] and written to `dataset_manifest.json`.
#[derive(Clone, Debug, Default)]
pub struct PipelineReport {
    pub files_read: usize,
    pub raw_docs: u64,
    pub candidate_units: u64,
    pub train_docs: u64,
    pub val_docs: u64,
    pub train_chars: u64,
    pub val_chars: u64,
    pub decontam_ngrams: usize,
    pub decontam_exact: usize,
    pub lang_counts: BTreeMap<String, u64>,
    pub drop_reasons: BTreeMap<String, u64>,
    pub elapsed_secs: f64,
}

impl PipelineReport {
    pub fn est_train_tokens(&self) -> u64 {
        let ja = *self.lang_counts.get("ja").unwrap_or(&0) as f64;
        let tot = (self.train_docs + self.val_docs).max(1) as f64;
        let ja_frac = (ja / tot).clamp(0.0, 1.0);
        // Approximate chars/token for CTOK: ~1.8 for JA, ~4.0 for EN/code
        let avg_cpt = 1.8 * ja_frac + 4.0 * (1.0 - ja_frac);
        (self.train_chars as f64 / avg_cpt) as u64
    }
}

/// Run the full preprocessing pipeline from raw `.txt` / `.jsonl` to `train.jsonl`, `val.jsonl`,
/// and `dataset_manifest.json`.
pub fn run_clean_pipeline(cfg: &PipelineConfig) -> std::io::Result<PipelineReport> {
    if cfg.inputs.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "no input files provided",
        ));
    }
    let t0 = Instant::now();
    fs::create_dir_all(&cfg.output_dir)?;

    let mut decontam = DecontamIndex::new(cfg.decontam_ngram);
    for df in &cfg.decontam_files {
        decontam.load_file(df)?;
    }

    let mut dedup = Deduplicator::new(
        cfg.enable_exact_dedup,
        cfg.enable_near_dedup,
        cfg.simhash_max_hamming,
    );

    let train_path = cfg.output_dir.join("train.jsonl");
    let val_path = cfg.output_dir.join("val.jsonl");
    let mut f_train = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&train_path)?);
    let mut f_val = BufWriter::with_capacity(1024 * 1024, File::create(&val_path)?);

    let mut report = PipelineReport {
        files_read: cfg.inputs.len(),
        decontam_ngrams: decontam.ngram_count(),
        decontam_exact: decontam.exact_count(),
        ..PipelineReport::default()
    };

    let mut group_buf: Vec<String> = Vec::new();
    let mut group_chars_acc = 0usize;
    let mut group_last_sha = [0u8; 16];
    let mut group_last_lang = "other".to_string();
    let mut group_last_src = String::new();

    let flush_group = |buf: &mut Vec<String>,
                       chars_acc: &mut usize,
                       sha_prefix: &[u8; 16],
                       lang: &str,
                       src: &str,
                       f_train: &mut BufWriter<File>,
                       f_val: &mut BufWriter<File>,
                       report: &mut PipelineReport|
     -> std::io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let joined = buf.join("\n");
        let n_chars = joined.chars().count() as u64;
        buf.clear();
        *chars_acc = 0;

        *report.lang_counts.entry(lang.to_string()).or_insert(0) += 1;
        if is_val_doc(sha_prefix, cfg.val_ratio, report.val_docs, cfg.max_val_docs) {
            write_jsonl_record(f_val, &joined, lang, src, None)?;
            report.val_docs += 1;
            report.val_chars += n_chars;
        } else {
            write_jsonl_record(f_train, &joined, lang, src, None)?;
            report.train_docs += 1;
            report.train_chars += n_chars;
        }
        Ok(())
    };

    enum UnitResult {
        Dropped(&'static str),
        Ready {
            full_text: String,
            body: String,
            lc_opt: Option<String>,
            lang: &'static str,
            sha_prefix: [u8; 16],
            simhash: u64,
        },
    }

    let process_raw_doc =
        |raw_doc: &str, cfg: &PipelineConfig, decontam: &DecontamIndex| -> Vec<UnitResult> {
            let norm = normalize_text(raw_doc, cfg.norm_mode);
            let cleaned = clean_text(&norm, &cfg.clean);
            if cleaned.is_empty() {
                return vec![UnitResult::Dropped("empty")];
            }
            let units: Vec<(Option<String>, String)> = if let Some(lc_len) = cfg.split_sentences_lc
            {
                split_ja_sentences_with_context(&cleaned, lc_len)
                    .into_iter()
                    .map(|(lc, ex)| (Some(lc), ex))
                    .collect()
            } else {
                vec![(None, cleaned)]
            };

            let mut out = Vec::with_capacity(units.len());
            for (lc_opt, body) in units {
                let lang = match check_quality(&body, &cfg.quality) {
                    Ok(l) => l,
                    Err(reason) => {
                        out.push(UnitResult::Dropped(reason.as_str()));
                        continue;
                    }
                };
                let full_text = match &lc_opt {
                    Some(lc) if !lc.is_empty() => format!("{lc}{body}"),
                    _ => body.clone(),
                };
                if decontam.is_contaminated(&full_text) {
                    out.push(UnitResult::Dropped("decontam_excluded"));
                    continue;
                }
                let (sha_prefix, simhash) = compute_fingerprint(&full_text, cfg.enable_near_dedup);
                out.push(UnitResult::Ready {
                    full_text,
                    body,
                    lc_opt,
                    lang: lang.as_str(),
                    sha_prefix,
                    simhash,
                });
            }
            out
        };

    let n_threads = cfg.threads.max(1);
    const PAR_BATCH_SIZE: usize = 4096;

    'files: for path in &cfg.inputs {
        let src_name = cfg.source_label.clone().unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("corpus")
                .to_string()
        });

        let mut io_err: Option<std::io::Error> = None;
        let mut hit_limit = false;
        let mut raw_batch: Vec<String> = if n_threads > 1 {
            Vec::with_capacity(PAR_BATCH_SIZE)
        } else {
            Vec::new()
        };

        let emit_units = |units: Vec<UnitResult>,
                          src_name: &str,
                          dedup: &mut Deduplicator,
                          group_buf: &mut Vec<String>,
                          group_chars_acc: &mut usize,
                          group_last_sha: &mut [u8; 16],
                          group_last_lang: &mut String,
                          group_last_src: &mut String,
                          f_train: &mut BufWriter<File>,
                          f_val: &mut BufWriter<File>,
                          report: &mut PipelineReport|
         -> std::io::Result<()> {
            for u in units {
                match u {
                    UnitResult::Dropped("empty") => {
                        *report.drop_reasons.entry("empty".to_string()).or_insert(0) += 1;
                    }
                    UnitResult::Dropped(reason) => {
                        report.candidate_units += 1;
                        *report.drop_reasons.entry(reason.to_string()).or_insert(0) += 1;
                    }
                    UnitResult::Ready {
                        full_text,
                        body,
                        lc_opt,
                        lang,
                        sha_prefix,
                        simhash,
                    } => {
                        report.candidate_units += 1;
                        let sha_prefix =
                            match dedup.check_and_insert_precomputed(sha_prefix, simhash) {
                                DedupOutcome::Unique { sha256_prefix, .. } => sha256_prefix,
                                DedupOutcome::ExactDuplicate => {
                                    *report
                                        .drop_reasons
                                        .entry("exact_dup".to_string())
                                        .or_insert(0) += 1;
                                    continue;
                                }
                                DedupOutcome::NearDuplicate => {
                                    *report
                                        .drop_reasons
                                        .entry("near_dup".to_string())
                                        .or_insert(0) += 1;
                                    continue;
                                }
                            };

                        if let Some(target_chars) = cfg.group_chars {
                            *group_chars_acc += full_text.chars().count();
                            group_buf.push(full_text);
                            *group_last_sha = sha_prefix;
                            *group_last_lang = lang.to_string();
                            *group_last_src = src_name.to_string();
                            if *group_chars_acc >= target_chars {
                                flush_group(
                                    group_buf,
                                    group_chars_acc,
                                    group_last_sha,
                                    group_last_lang,
                                    group_last_src,
                                    f_train,
                                    f_val,
                                    report,
                                )?;
                            }
                        } else {
                            let n_chars = full_text.chars().count() as u64;
                            let ime_pair = lc_opt.as_deref().map(|lc| (lc, body.as_str()));
                            *report.lang_counts.entry(lang.to_string()).or_insert(0) += 1;
                            if is_val_doc(
                                &sha_prefix,
                                cfg.val_ratio,
                                report.val_docs,
                                cfg.max_val_docs,
                            ) {
                                report.val_docs += 1;
                                report.val_chars += n_chars;
                                write_jsonl_record(f_val, &full_text, lang, src_name, ime_pair)?;
                            } else {
                                report.train_docs += 1;
                                report.train_chars += n_chars;
                                write_jsonl_record(f_train, &full_text, lang, src_name, ime_pair)?;
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        let flush_par_batch = |batch: &mut Vec<String>,
                               src_name: &str,
                               dedup: &mut Deduplicator,
                               group_buf: &mut Vec<String>,
                               group_chars_acc: &mut usize,
                               group_last_sha: &mut [u8; 16],
                               group_last_lang: &mut String,
                               group_last_src: &mut String,
                               f_train: &mut BufWriter<File>,
                               f_val: &mut BufWriter<File>,
                               report: &mut PipelineReport|
         -> std::io::Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            let per_t = batch.len().div_ceil(n_threads);
            let chunks: Vec<Vec<Vec<UnitResult>>> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for chunk in batch.chunks(per_t) {
                    let dec_ref = &decontam;
                    handles.push(s.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for raw in chunk {
                            local.push(process_raw_doc(raw, cfg, dec_ref));
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("worker thread panicked"))
                    .collect()
            });
            batch.clear();
            for chunk_res in chunks {
                for units in chunk_res {
                    emit_units(
                        units,
                        src_name,
                        dedup,
                        group_buf,
                        group_chars_acc,
                        group_last_sha,
                        group_last_lang,
                        group_last_src,
                        f_train,
                        f_val,
                        report,
                    )?;
                }
            }
            Ok(())
        };

        stream_documents(
            path,
            &cfg.json_field,
            cfg.join_lc_ex,
            cfg.txt_split,
            |raw_doc| {
                if hit_limit || io_err.is_some() {
                    return;
                }
                if let Some(lim) = cfg.max_input_docs {
                    if report.raw_docs >= lim {
                        hit_limit = true;
                        return;
                    }
                }
                report.raw_docs += 1;

                if n_threads > 1 {
                    raw_batch.push(raw_doc);
                    if raw_batch.len() >= PAR_BATCH_SIZE {
                        if let Err(e) = flush_par_batch(
                            &mut raw_batch,
                            &src_name,
                            &mut dedup,
                            &mut group_buf,
                            &mut group_chars_acc,
                            &mut group_last_sha,
                            &mut group_last_lang,
                            &mut group_last_src,
                            &mut f_train,
                            &mut f_val,
                            &mut report,
                        ) {
                            io_err = Some(e);
                        }
                    }
                } else {
                    let units = process_raw_doc(&raw_doc, cfg, &decontam);
                    if let Err(e) = emit_units(
                        units,
                        &src_name,
                        &mut dedup,
                        &mut group_buf,
                        &mut group_chars_acc,
                        &mut group_last_sha,
                        &mut group_last_lang,
                        &mut group_last_src,
                        &mut f_train,
                        &mut f_val,
                        &mut report,
                    ) {
                        io_err = Some(e);
                    }
                }
            },
        )?;

        if io_err.is_none() && !raw_batch.is_empty() {
            flush_par_batch(
                &mut raw_batch,
                &src_name,
                &mut dedup,
                &mut group_buf,
                &mut group_chars_acc,
                &mut group_last_sha,
                &mut group_last_lang,
                &mut group_last_src,
                &mut f_train,
                &mut f_val,
                &mut report,
            )?;
        }

        if let Some(e) = io_err {
            return Err(e);
        }
        if hit_limit {
            break 'files;
        }
    }

    if cfg.group_chars.is_some() && !group_buf.is_empty() {
        flush_group(
            &mut group_buf,
            &mut group_chars_acc,
            &group_last_sha,
            &group_last_lang,
            &group_last_src,
            &mut f_train,
            &mut f_val,
            &mut report,
        )?;
    }

    f_train.flush()?;
    f_val.flush()?;
    report.elapsed_secs = t0.elapsed().as_secs_f64();

    write_clean_manifest(&cfg.output_dir.join("dataset_manifest.json"), cfg, &report)?;
    Ok(report)
}

fn write_clean_manifest(
    path: &Path,
    cfg: &PipelineConfig,
    report: &PipelineReport,
) -> std::io::Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "{{")?;
    writeln!(f, "  \"tool\": \"combu-corpus\",")?;
    writeln!(f, "  \"norm_mode\": \"{}\",", cfg.norm_mode.as_str())?;
    writeln!(f, "  \"profile\": \"{}\",", cfg.quality.profile.as_str())?;
    writeln!(f, "  \"exact_dedup\": {},", cfg.enable_exact_dedup)?;
    writeln!(f, "  \"near_dedup\": {},", cfg.enable_near_dedup)?;
    writeln!(f, "  \"simhash_max_hamming\": {},", cfg.simhash_max_hamming)?;
    writeln!(f, "  \"decontam_ngram\": {},", cfg.decontam_ngram)?;
    writeln!(
        f,
        "  \"decontam_ngrams_indexed\": {},",
        report.decontam_ngrams
    )?;
    writeln!(
        f,
        "  \"decontam_exact_indexed\": {},",
        report.decontam_exact
    )?;
    writeln!(f, "  \"files_read\": {},", report.files_read)?;
    writeln!(f, "  \"raw_docs\": {},", report.raw_docs)?;
    writeln!(f, "  \"candidate_units\": {},", report.candidate_units)?;
    writeln!(f, "  \"train_docs\": {},", report.train_docs)?;
    writeln!(f, "  \"val_docs\": {},", report.val_docs)?;
    writeln!(f, "  \"train_chars\": {},", report.train_chars)?;
    writeln!(f, "  \"val_chars\": {},", report.val_chars)?;
    writeln!(f, "  \"est_train_tokens\": {},", report.est_train_tokens())?;
    writeln!(f, "  \"elapsed_secs\": {:.3},", report.elapsed_secs)?;

    writeln!(f, "  \"lang_counts\": {{")?;
    for (i, (k, v)) in report.lang_counts.iter().enumerate() {
        let comma = if i + 1 < report.lang_counts.len() {
            ","
        } else {
            ""
        };
        write!(f, "    \"")?;
        write_json_escaped(&mut f, k)?;
        writeln!(f, "\": {v}{comma}")?;
    }
    writeln!(f, "  }},")?;

    writeln!(f, "  \"drop_reasons\": {{")?;
    for (i, (k, v)) in report.drop_reasons.iter().enumerate() {
        let comma = if i + 1 < report.drop_reasons.len() {
            ","
        } else {
            ""
        };
        write!(f, "    \"")?;
        write_json_escaped(&mut f, k)?;
        writeln!(f, "\": {v}{comma}")?;
    }
    writeln!(f, "  }}")?;
    writeln!(f, "}}")?;
    f.flush()
}

/// Standalone leakage audit report.
#[derive(Clone, Debug)]
pub struct AuditReport {
    pub docs_scanned: u64,
    pub contaminated_docs: u64,
    pub samples: Vec<String>,
    pub elapsed_secs: f64,
}

/// Audit `.txt`/`.jsonl` files against a benchmark decontamination index without modifying them.
pub fn run_decontam_audit(
    input_spec: &str,
    json_field: &str,
    bench_files: &[PathBuf],
    ngram_len: usize,
    max_samples: usize,
) -> std::io::Result<AuditReport> {
    let t0 = Instant::now();
    let files = collect_input_files(input_spec);
    let mut idx = DecontamIndex::new(ngram_len);
    for bf in bench_files {
        idx.load_file(bf)?;
    }

    let mut docs_scanned = 0u64;
    let mut contaminated_docs = 0u64;
    let mut samples = Vec::new();

    for p in &files {
        stream_documents(p, json_field, false, TxtSplitMode::Lines, |doc| {
            docs_scanned += 1;
            if idx.is_contaminated(&doc) {
                contaminated_docs += 1;
                if samples.len() < max_samples {
                    let preview: String = doc.chars().take(100).collect();
                    samples.push(preview);
                }
            }
        })?;
    }

    Ok(AuditReport {
        docs_scanned,
        contaminated_docs,
        samples,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Quick corpus inspection summary.
#[derive(Clone, Debug, Default)]
pub struct InspectReport {
    pub files: usize,
    pub docs: u64,
    pub total_chars: u64,
    pub min_chars: usize,
    pub max_chars: usize,
    pub lang_counts: BTreeMap<String, u64>,
    pub exact_dup_docs: u64,
    pub elapsed_secs: f64,
}

pub fn run_inspect(
    input_spec: &str,
    json_field: &str,
    txt_split: TxtSplitMode,
    max_docs: Option<u64>,
) -> std::io::Result<InspectReport> {
    let t0 = Instant::now();
    let files = collect_input_files(input_spec);
    let mut dd = Deduplicator::new(true, false, 0);
    let mut rep = InspectReport {
        files: files.len(),
        min_chars: usize::MAX,
        ..InspectReport::default()
    };

    for p in &files {
        let mut stop = false;
        stream_documents(p, json_field, false, txt_split, |doc| {
            if stop {
                return;
            }
            if let Some(lim) = max_docs {
                if rep.docs >= lim {
                    stop = true;
                    return;
                }
            }
            let st = analyze_chars(&doc);
            let lang = detect_lang(&doc, &st);
            rep.docs += 1;
            rep.total_chars += st.total as u64;
            rep.min_chars = rep.min_chars.min(st.total);
            rep.max_chars = rep.max_chars.max(st.total);
            *rep.lang_counts
                .entry(lang.as_str().to_string())
                .or_insert(0) += 1;
            if matches!(dd.check_and_insert(&doc), DedupOutcome::ExactDuplicate) {
                rep.exact_dup_docs += 1;
            }
        })?;
        if stop {
            break;
        }
    }

    if rep.docs == 0 {
        rep.min_chars = 0;
    }
    rep.elapsed_secs = t0.elapsed().as_secs_f64();
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality::QualityProfile;

    #[test]
    fn end_to_end_clean_and_audit() {
        let tmp = std::env::temp_dir().join("combu_corpus_test_e2e");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let raw_txt = tmp.join("raw.txt");
        fs::write(
            &raw_txt,
            concat!(
                "日本語の自然言語処理では、大規模な事前学習コーパスからノイズや重複を取り除くことが重要である。さらに高品質な文書を選別することで、モデルの汎化性能を着実に高めることができる。\n",
                "日本語の自然言語処理では、大規模な事前学習コーパスからノイズや重複を取り除くことが重要である。さらに高品質な文書を選別することで、モデルの汎化性能を着実に高めることができる。\n",
                "日本語の自然言語処理では、大規模な事前学習コーパスからノイズや重複を取り除くことが重要である。さらに高品質な文書を選別することで、モデルの汎化性能を着実に高めることができる！\n",
                "プライバシーポリシーはこちらをご確認ください\n",
                "評価ベンチマークに含まれる秘密のテスト文章がそのまま学習コーパスへ混入しているケースを検証します。\n",
                "富士山の標高は約三千七百七十六メートルであり、日本で最も高い独立峰として知られている。\n",
                "短い\n",
            ),
        )
        .unwrap();

        let bench_tsv = tmp.join("eval.tsv");
        fs::write(
            &bench_tsv,
            "ひみつ\t評価ベンチマークに含まれる秘密のテスト文章\n",
        )
        .unwrap();

        let out_dir = tmp.join("out");
        let cfg = PipelineConfig {
            inputs: vec![raw_txt],
            output_dir: out_dir.clone(),
            quality: QualityConfig {
                profile: QualityProfile::GeneralJa,
                ..QualityConfig::default()
            },
            decontam_files: vec![bench_tsv.clone()],
            decontam_ngram: 8,
            val_ratio: 0.0,
            ..PipelineConfig::default()
        };

        let rep = run_clean_pipeline(&cfg).unwrap();
        assert_eq!(rep.train_docs, 2);
        assert_eq!(rep.drop_reasons.get("exact_dup"), Some(&1));
        assert_eq!(rep.drop_reasons.get("near_dup"), Some(&1));
        assert_eq!(rep.drop_reasons.get("decontam_excluded"), Some(&1));
        assert_eq!(rep.drop_reasons.get("too_short"), Some(&1));

        // Verify zero leakage on emitted train.jsonl
        let audit = run_decontam_audit(
            &out_dir.join("train.jsonl").display().to_string(),
            "text",
            &[bench_tsv],
            8,
            5,
        )
        .unwrap();
        assert_eq!(audit.docs_scanned, 2);
        assert_eq!(audit.contaminated_docs, 0);

        // Verify threads=4 produces byte-identical train.jsonl to threads=1
        let out_dir_4t = tmp.join("out_4t");
        let cfg_4t = PipelineConfig {
            output_dir: out_dir_4t.clone(),
            threads: 4,
            ..cfg
        };
        let rep_4t = run_clean_pipeline(&cfg_4t).unwrap();
        assert_eq!(rep_4t.train_docs, rep.train_docs);
        assert_eq!(rep_4t.drop_reasons, rep.drop_reasons);
        assert_eq!(
            fs::read(out_dir.join("train.jsonl")).unwrap(),
            fs::read(out_dir_4t.join("train.jsonl")).unwrap()
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
