//! `combu-corpus` — Zero-dependency (`std`-only) Pure-Rust corpus preprocessing pipeline.
//!
//! Pipeline stages:
//! 1. Streaming `.txt` / `.jsonl` ingestion (`lines` / `paragraphs` / `whole` + optional sentence split)
//! 2. Unicode normalization (`raw` / `safe` [preserves CJK variants] / `compat`)
//! 3. Structural cleaning (HTML, EN/JA boilerplate, Wikipedia markup, optional URL/PII redaction)
//! 4. Domain-aware quality gates (`auto` / `general-en` / `general-ja` / `short-ja` / `code`)
//! 5. O(L) cache-resident Bloom + rolling Rabin-Karp benchmark decontamination (`.txt` / `.tsv` / `.jsonl` / `.json`)
//! 6. Exact SHA-256 + Densified OPH-64 MinHash 8-band LSH near-duplicate removal
//! 7. Deterministic post-dedup Train / Val splitting, optional paragraph grouping, and manifest output

pub mod ccrp;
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

use crate::clean::{clean_text, clean_text_into, CleanConfig};
use crate::decontam::DecontamIndex;
use crate::dedup::{compute_fingerprint_canonical, DedupOutcome, Deduplicator, NearSig};
use crate::io::{
    append_jsonl_record_bytes, collect_input_files, extract_jsonl_doc, extract_jsonl_doc_into,
    format_jsonl_record_bytes, split_ja_sentences_with_context, stream_documents,
    stream_raw_byte_chunks, write_json_escaped, write_jsonl_record, TxtSplitMode,
};
use crate::normalize::{
    canonical_for_match, canonical_for_match_into, normalize_text, normalize_text_into, NormMode,
};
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
    /// Optional sentence-splitting mode: split into Japanese sentences with rolling `left_context`.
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
    let mut f_train = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&train_path)?);
    let mut f_val = BufWriter::with_capacity(2 * 1024 * 1024, File::create(&val_path)?);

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

    #[allow(clippy::large_enum_variant)]
    enum UnitResult {
        Dropped(&'static str),
        Ready {
            /// Set when `group_chars.is_some()` (needed to assemble grouped paragraphs).
            full_text: Option<String>,
            /// Pre-formatted escaped JSONL line bytes computed inside parallel workers when `group_chars.is_none()`.
            jsonl_bytes: Option<Vec<u8>>,
            n_chars: u64,
            lang: &'static str,
            sha_prefix: [u8; 16],
            near_sig: NearSig,
        },
    }

    let process_raw_doc = |raw_doc: &str,
                           src_name: &str,
                           cfg: &PipelineConfig,
                           decontam: &DecontamIndex|
     -> Vec<UnitResult> {
        let norm = normalize_text(raw_doc, cfg.norm_mode);
        let cleaned = clean_text(&norm, &cfg.clean);
        if cleaned.is_empty() {
            return vec![UnitResult::Dropped("empty")];
        }
        let units: Vec<(Option<String>, String)> = if let Some(lc_len) = cfg.split_sentences_lc {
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
            // Compute canonical string ONCE and share across decontamination & deduplication.
            let canon = canonical_for_match(&full_text);
            if decontam.is_contaminated_canonical(&canon) {
                out.push(UnitResult::Dropped("decontam_excluded"));
                continue;
            }
            let (sha_prefix, near_sig) =
                compute_fingerprint_canonical(&canon, cfg.enable_near_dedup);
            let n_chars = if full_text.is_ascii() {
                full_text.len() as u64
            } else {
                full_text.chars().count() as u64
            };
            let lang_str = lang.as_str();
            if cfg.group_chars.is_some() {
                out.push(UnitResult::Ready {
                    full_text: Some(full_text),
                    jsonl_bytes: None,
                    n_chars,
                    lang: lang_str,
                    sha_prefix,
                    near_sig,
                });
            } else {
                let ime_pair = lc_opt.as_deref().map(|lc| (lc, body.as_str()));
                let jsonl_bytes =
                    format_jsonl_record_bytes(&full_text, lang_str, src_name, ime_pair);
                out.push(UnitResult::Ready {
                    full_text: None,
                    jsonl_bytes: Some(jsonl_bytes),
                    n_chars,
                    lang: lang_str,
                    sha_prefix,
                    near_sig,
                });
            }
        }
        out
    };

    let n_threads = cfg.threads.max(1);
    const PAR_BATCH_SIZE: usize = 2048;
    let key_pat = format!("\"{}\"", cfg.json_field);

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
                        jsonl_bytes,
                        n_chars,
                        lang,
                        sha_prefix,
                        near_sig,
                    } => {
                        report.candidate_units += 1;
                        let sha_prefix =
                            match dedup.check_and_insert_precomputed(sha_prefix, near_sig) {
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
                            if let Some(ft) = full_text {
                                *group_chars_acc += n_chars as usize;
                                group_buf.push(ft);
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
                            }
                        } else if let Some(line_bytes) = jsonl_bytes {
                            *report.lang_counts.entry(lang.to_string()).or_insert(0) += 1;
                            if is_val_doc(
                                &sha_prefix,
                                cfg.val_ratio,
                                report.val_docs,
                                cfg.max_val_docs,
                            ) {
                                report.val_docs += 1;
                                report.val_chars += n_chars;
                                f_val.write_all(&line_bytes)?;
                            } else {
                                report.train_docs += 1;
                                report.train_chars += n_chars;
                                f_train.write_all(&line_bytes)?;
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        let is_jsonl = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| matches!(e.to_ascii_lowercase().as_str(), "jsonl" | "ndjson"))
            .unwrap_or(false);

        if is_jsonl && n_threads > 1 && cfg.group_chars.is_none() {
            // Persistent worker pool + raw byte chunk streaming (zero per-batch thread spawning,
            // zero per-line String allocation on reader thread, packed output bytes per chunk).
            let remaining = cfg
                .max_input_docs
                .map(|lim| lim.saturating_sub(report.raw_docs));
            if remaining == Some(0) {
                break 'files;
            }

            #[allow(clippy::large_enum_variant)]
            enum PackedUnit {
                Dropped(&'static str),
                Ready {
                    byte_start: u32,
                    byte_len: u32,
                    n_chars: u64,
                    lang: &'static str,
                    sha_prefix: [u8; 16],
                    near_sig: NearSig,
                },
            }

            struct ChunkOut {
                raw_parsed: u64,
                units: Vec<PackedUnit>,
                out_bytes: Vec<u8>,
            }

            let (work_tx, work_rx) = std::sync::mpsc::sync_channel::<(u64, Vec<u8>)>(n_threads * 2);
            let (res_tx, res_rx) = std::sync::mpsc::sync_channel::<(u64, ChunkOut)>(n_threads * 2);
            let (w_tx, w_rx) = std::sync::mpsc::sync_channel::<(bool, Vec<u8>)>(8);
            let work_rx = std::sync::Arc::new(std::sync::Mutex::new(work_rx));
            let mut reader_err: Option<std::io::Error> = None;
            let mut writer_err: Option<std::io::Error> = None;

            let key_pat_ref = &key_pat;
            let src_name_ref = &src_name;
            let dec_ref = &decontam;

            let mut local_drops: BTreeMap<&'static str, u64> = BTreeMap::new();
            let mut local_langs: BTreeMap<&'static str, u64> = BTreeMap::new();

            thread::scope(|s| {
                // 1. Producer thread: streams 1 MiB newline-aligned raw byte chunks.
                let r_err = &mut reader_err;
                let reader_path = path.clone();
                s.spawn(move || {
                    let mut seq = 0u64;
                    let r = stream_raw_byte_chunks(&reader_path, 1024 * 1024, remaining, |chunk| {
                        if work_tx.send((seq, chunk)).is_err() {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::BrokenPipe,
                                "worker pool disconnected",
                            ));
                        }
                        seq += 1;
                        Ok(())
                    });
                    if let Err(e) = r {
                        if e.kind() != std::io::ErrorKind::BrokenPipe {
                            *r_err = Some(e);
                        }
                    }
                    drop(work_tx);
                });

                // 2. Dedicated background writer thread: overlaps disk writes with worker compute & dedup.
                let w_err = &mut writer_err;
                let f_train_ref = &mut f_train;
                let f_val_ref = &mut f_val;
                s.spawn(move || {
                    for (is_val, buf) in w_rx {
                        if w_err.is_some() {
                            continue;
                        }
                        let res = if is_val {
                            f_val_ref.write_all(&buf)
                        } else {
                            f_train_ref.write_all(&buf)
                        };
                        if let Err(e) = res {
                            *w_err = Some(e);
                        }
                    }
                });

                // 3. Persistent worker pool: spawned ONCE, reuses per-worker scratch buffers until EOF.
                for _ in 0..n_threads {
                    let rx_clone = std::sync::Arc::clone(&work_rx);
                    let tx_clone = res_tx.clone();
                    s.spawn(move || {
                        let mut doc_buf = String::with_capacity(16 * 1024);
                        let mut norm_buf = String::with_capacity(16 * 1024);
                        let mut clean_buf = String::with_capacity(16 * 1024);
                        let mut canon_buf = String::with_capacity(16 * 1024);
                        loop {
                            let item = {
                                let guard = rx_clone.lock().expect("work queue poisoned");
                                guard.recv()
                            };
                            let Ok((seq, chunk)) = item else {
                                break;
                            };
                            let mut raw_parsed = 0u64;
                            let mut units = Vec::with_capacity(1024);
                            let mut out_bytes = Vec::with_capacity(chunk.len());

                            for raw_line_bytes in chunk.split(|&b| b == b'\n') {
                                let trimmed_bytes =
                                    raw_line_bytes.strip_suffix(b"\r").unwrap_or(raw_line_bytes);
                                if trimmed_bytes.is_empty() {
                                    continue;
                                }
                                let line_cow = String::from_utf8_lossy(trimmed_bytes);
                                let line = line_cow.trim();
                                if line.is_empty() {
                                    continue;
                                }
                                if !extract_jsonl_doc_into(
                                    line,
                                    key_pat_ref,
                                    cfg.join_lc_ex,
                                    &mut doc_buf,
                                ) {
                                    continue;
                                }
                                raw_parsed += 1;

                                normalize_text_into(&doc_buf, cfg.norm_mode, &mut norm_buf);
                                clean_text_into(&norm_buf, &cfg.clean, &mut clean_buf);
                                if clean_buf.is_empty() {
                                    units.push(PackedUnit::Dropped("empty"));
                                    continue;
                                }
                                if let Some(lc_len) = cfg.split_sentences_lc {
                                    for (lc, body) in
                                        split_ja_sentences_with_context(&clean_buf, lc_len)
                                    {
                                        let lang = match check_quality(&body, &cfg.quality) {
                                            Ok(l) => l,
                                            Err(reason) => {
                                                units.push(PackedUnit::Dropped(reason.as_str()));
                                                continue;
                                            }
                                        };
                                        let full_text = if lc.is_empty() {
                                            body.clone()
                                        } else {
                                            format!("{lc}{body}")
                                        };
                                        canonical_for_match_into(&full_text, &mut canon_buf);
                                        if dec_ref.is_contaminated_canonical(&canon_buf) {
                                            units.push(PackedUnit::Dropped("decontam_excluded"));
                                            continue;
                                        }
                                        let (sha_prefix, near_sig) = compute_fingerprint_canonical(
                                            &canon_buf,
                                            cfg.enable_near_dedup,
                                        );
                                        let n_chars = if full_text.is_ascii() {
                                            full_text.len() as u64
                                        } else {
                                            full_text.chars().count() as u64
                                        };
                                        let lang_str = lang.as_str();
                                        let start = out_bytes.len() as u32;
                                        append_jsonl_record_bytes(
                                            &mut out_bytes,
                                            &full_text,
                                            lang_str,
                                            src_name_ref,
                                            Some((lc.as_str(), body.as_str())),
                                        );
                                        let len = out_bytes.len() as u32 - start;
                                        units.push(PackedUnit::Ready {
                                            byte_start: start,
                                            byte_len: len,
                                            n_chars,
                                            lang: lang_str,
                                            sha_prefix,
                                            near_sig,
                                        });
                                    }
                                } else {
                                    let lang = match check_quality(&clean_buf, &cfg.quality) {
                                        Ok(l) => l,
                                        Err(reason) => {
                                            units.push(PackedUnit::Dropped(reason.as_str()));
                                            continue;
                                        }
                                    };
                                    canonical_for_match_into(&clean_buf, &mut canon_buf);
                                    if dec_ref.is_contaminated_canonical(&canon_buf) {
                                        units.push(PackedUnit::Dropped("decontam_excluded"));
                                        continue;
                                    }
                                    let (sha_prefix, near_sig) = compute_fingerprint_canonical(
                                        &canon_buf,
                                        cfg.enable_near_dedup,
                                    );
                                    let n_chars = if clean_buf.is_ascii() {
                                        clean_buf.len() as u64
                                    } else {
                                        clean_buf.chars().count() as u64
                                    };
                                    let lang_str = lang.as_str();
                                    let start = out_bytes.len() as u32;
                                    append_jsonl_record_bytes(
                                        &mut out_bytes,
                                        &clean_buf,
                                        lang_str,
                                        src_name_ref,
                                        None,
                                    );
                                    let len = out_bytes.len() as u32 - start;
                                    units.push(PackedUnit::Ready {
                                        byte_start: start,
                                        byte_len: len,
                                        n_chars,
                                        lang: lang_str,
                                        sha_prefix,
                                        near_sig,
                                    });
                                }
                            }

                            let _ = tx_clone.send((
                                seq,
                                ChunkOut {
                                    raw_parsed,
                                    units,
                                    out_bytes,
                                },
                            ));
                        }
                    });
                }
                drop(work_rx);
                drop(res_tx);

                // 4. Collector (main thread): reorder by `seq`, deduplicate & pack 2 MiB output slabs for writer.
                let mut pending: BTreeMap<u64, ChunkOut> = BTreeMap::new();
                let mut next_seq = 0u64;
                const WRITE_SLAB: usize = 2 * 1024 * 1024;
                let mut train_slab = Vec::with_capacity(WRITE_SLAB + 65536);
                let mut val_slab = Vec::with_capacity(256 * 1024);

                for (seq, chunk_out) in res_rx {
                    pending.insert(seq, chunk_out);
                    while let Some(co) = pending.remove(&next_seq) {
                        next_seq += 1;
                        report.raw_docs += co.raw_parsed;
                        for u in co.units {
                            match u {
                                PackedUnit::Dropped("empty") => {
                                    *local_drops.entry("empty").or_insert(0) += 1;
                                }
                                PackedUnit::Dropped(reason) => {
                                    report.candidate_units += 1;
                                    *local_drops.entry(reason).or_insert(0) += 1;
                                }
                                PackedUnit::Ready {
                                    byte_start,
                                    byte_len,
                                    n_chars,
                                    lang,
                                    sha_prefix,
                                    near_sig,
                                } => {
                                    report.candidate_units += 1;
                                    let sha_prefix = match dedup
                                        .check_and_insert_precomputed(sha_prefix, near_sig)
                                    {
                                        DedupOutcome::Unique { sha256_prefix, .. } => sha256_prefix,
                                        DedupOutcome::ExactDuplicate => {
                                            *local_drops.entry("exact_dup").or_insert(0) += 1;
                                            continue;
                                        }
                                        DedupOutcome::NearDuplicate => {
                                            *local_drops.entry("near_dup").or_insert(0) += 1;
                                            continue;
                                        }
                                    };
                                    *local_langs.entry(lang).or_insert(0) += 1;
                                    let slice = &co.out_bytes
                                        [byte_start as usize..(byte_start + byte_len) as usize];
                                    if is_val_doc(
                                        &sha_prefix,
                                        cfg.val_ratio,
                                        report.val_docs,
                                        cfg.max_val_docs,
                                    ) {
                                        report.val_docs += 1;
                                        report.val_chars += n_chars;
                                        val_slab.extend_from_slice(slice);
                                        if val_slab.len() >= 256 * 1024 {
                                            let full = std::mem::replace(
                                                &mut val_slab,
                                                Vec::with_capacity(256 * 1024),
                                            );
                                            let _ = w_tx.send((true, full));
                                        }
                                    } else {
                                        report.train_docs += 1;
                                        report.train_chars += n_chars;
                                        train_slab.extend_from_slice(slice);
                                        if train_slab.len() >= WRITE_SLAB {
                                            let full = std::mem::replace(
                                                &mut train_slab,
                                                Vec::with_capacity(WRITE_SLAB + 65536),
                                            );
                                            let _ = w_tx.send((false, full));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if !train_slab.is_empty() {
                    let _ = w_tx.send((false, train_slab));
                }
                if !val_slab.is_empty() {
                    let _ = w_tx.send((true, val_slab));
                }
                drop(w_tx);
            });

            for (k, v) in local_drops {
                *report.drop_reasons.entry(k.to_string()).or_insert(0) += v;
            }
            for (k, v) in local_langs {
                *report.lang_counts.entry(k.to_string()).or_insert(0) += v;
            }

            if let Some(e) = reader_err.or(writer_err) {
                return Err(e);
            }
            if let Some(lim) = cfg.max_input_docs {
                if report.raw_docs >= lim {
                    break 'files;
                }
            }
            continue 'files;
        }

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
                            local.push(process_raw_doc(raw, src_name, cfg, dec_ref));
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
                    let units = process_raw_doc(&raw_doc, &src_name, cfg, &decontam);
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
/// Automatically parallelizes JSONL parsing & O(L) rolling Rabin-Karp scanning across CPU cores.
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

    let n_threads = thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(1);
    let key_pat = format!("\"{json_field}\"");

    let mut docs_scanned = 0u64;
    let mut contaminated_docs = 0u64;
    let mut samples = Vec::new();

    for p in &files {
        let is_jsonl = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| matches!(e.to_ascii_lowercase().as_str(), "jsonl" | "ndjson"))
            .unwrap_or(false);

        if is_jsonl && n_threads > 1 {
            let (work_tx, work_rx) = std::sync::mpsc::sync_channel::<(u64, Vec<u8>)>(n_threads * 2);
            let work_rx = std::sync::Arc::new(std::sync::Mutex::new(work_rx));
            let mut reader_err: Option<std::io::Error> = None;

            let idx_ref = &idx;
            let key_pat_ref = &key_pat;

            type AuditSample = (u64, usize, String);
            let partials: Vec<(u64, u64, Vec<AuditSample>)> = thread::scope(|s| {
                let r_err = &mut reader_err;
                let reader_path = p.clone();
                s.spawn(move || {
                    let mut seq = 0u64;
                    let r = stream_raw_byte_chunks(&reader_path, 512 * 1024, None, |chunk| {
                        if work_tx.send((seq, chunk)).is_err() {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::BrokenPipe,
                                "audit worker pool disconnected",
                            ));
                        }
                        seq += 1;
                        Ok(())
                    });
                    if let Err(e) = r {
                        if e.kind() != std::io::ErrorKind::BrokenPipe {
                            *r_err = Some(e);
                        }
                    }
                    drop(work_tx);
                });

                let mut handles = Vec::with_capacity(n_threads);
                for _ in 0..n_threads {
                    let rx_clone = std::sync::Arc::clone(&work_rx);
                    handles.push(s.spawn(move || {
                        let mut sc = 0u64;
                        let mut ct = 0u64;
                        let mut loc_samples = Vec::new();
                        loop {
                            let item = {
                                let guard = rx_clone.lock().expect("audit queue poisoned");
                                guard.recv()
                            };
                            let Ok((seq, chunk)) = item else {
                                break;
                            };
                            let mut local_idx = 0usize;
                            for raw_line_bytes in chunk.split(|&b| b == b'\n') {
                                let trimmed =
                                    raw_line_bytes.strip_suffix(b"\r").unwrap_or(raw_line_bytes);
                                if trimmed.is_empty() {
                                    continue;
                                }
                                let line_cow = String::from_utf8_lossy(trimmed);
                                let line = line_cow.trim();
                                if line.is_empty() {
                                    continue;
                                }
                                if let Some(doc) = extract_jsonl_doc(line, key_pat_ref, false) {
                                    sc += 1;
                                    if idx_ref.is_contaminated(&doc) {
                                        ct += 1;
                                        if loc_samples.len() < max_samples {
                                            loc_samples.push((
                                                seq,
                                                local_idx,
                                                doc.chars().take(100).collect(),
                                            ));
                                        }
                                    }
                                    local_idx += 1;
                                }
                            }
                        }
                        (sc, ct, loc_samples)
                    }));
                }
                drop(work_rx);
                handles
                    .into_iter()
                    .map(|h| h.join().expect("audit worker panicked"))
                    .collect()
            });
            if let Some(e) = reader_err {
                return Err(e);
            }
            let mut all_samples: Vec<(u64, usize, String)> = Vec::new();
            for (sc, ct, loc_samples) in partials {
                docs_scanned += sc;
                contaminated_docs += ct;
                all_samples.extend(loc_samples);
            }
            all_samples.sort_by_key(|(seq, idx, _)| (*seq, *idx));
            for (_, _, sample) in all_samples {
                if samples.len() >= max_samples {
                    break;
                }
                samples.push(sample);
            }
        } else {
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

    #[test]
    fn parallel_jsonl_is_bit_exact_with_serial() {
        let tmp = std::env::temp_dir().join("combu_corpus_test_jsonl_par");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let raw_jsonl = tmp.join("raw.jsonl");
        fs::write(
            &raw_jsonl,
            concat!(
                "{\"text\":\"Streaming text preprocessing pipelines normalize whitespace, strip web boilerplate, filter repetitive outputs, and remove exact and near-duplicate records before model training begins on large multilingual corpora.\\nSecond paragraph with \\\"quotes\\\" and unicode 髙橋.\"}\n",
                "{\"text\":\"Streaming text preprocessing pipelines normalize whitespace, strip web boilerplate, filter repetitive outputs, and remove exact and near-duplicate records before model training begins on large multilingual corpora.\\nSecond paragraph with \\\"quotes\\\" and unicode 髙橋.\"}\n",
                "{\"text\":\"Streaming text preprocessing pipelines normalize whitespace, strip web boilerplate, filter repetitive outputs, and remove exact and near-duplicate records before model training begins on large multilingual corpora!\\nSecond paragraph with \\\"quotes\\\" and unicode 髙橋.\"}\n",
                "{\"text\":\"This secret benchmark evaluation item must be excluded cleanly by the rolling Rabin-Karp decontamination pass before training begins on any shard, and this extra sentence ensures the document exceeds the two-hundred character English minimum length gate.\"}\n",
                "{\"text\":\"Another independent English technical article covering compiler optimization, zero-dependency Rust tooling, streaming I/O pipelines, cache-resident Bloom filters, and deterministic parallel reduction across multi-core CPUs.\"}\n",
            ),
        )
        .unwrap();

        let bench_txt = tmp.join("bench.txt");
        fs::write(
            &bench_txt,
            "secret benchmark evaluation item must be excluded\n",
        )
        .unwrap();

        let out_1t = tmp.join("out_1t");
        let cfg_1t = PipelineConfig {
            inputs: vec![raw_jsonl],
            output_dir: out_1t.clone(),
            quality: QualityConfig {
                profile: QualityProfile::GeneralEn,
                ..QualityConfig::default()
            },
            decontam_files: vec![bench_txt],
            decontam_ngram: 13,
            val_ratio: 0.2,
            threads: 1,
            ..PipelineConfig::default()
        };
        let rep_1t = run_clean_pipeline(&cfg_1t).unwrap();
        assert_eq!(rep_1t.train_docs + rep_1t.val_docs, 2);
        assert_eq!(rep_1t.drop_reasons.get("exact_dup"), Some(&1));
        assert_eq!(rep_1t.drop_reasons.get("near_dup"), Some(&1));
        assert_eq!(rep_1t.drop_reasons.get("decontam_excluded"), Some(&1));

        let out_8t = tmp.join("out_8t");
        let cfg_8t = PipelineConfig {
            output_dir: out_8t.clone(),
            threads: 8,
            ..cfg_1t
        };
        let rep_8t = run_clean_pipeline(&cfg_8t).unwrap();
        assert_eq!(rep_8t.train_docs, rep_1t.train_docs);
        assert_eq!(rep_8t.val_docs, rep_1t.val_docs);
        assert_eq!(rep_8t.drop_reasons, rep_1t.drop_reasons);
        assert_eq!(
            fs::read(out_1t.join("train.jsonl")).unwrap(),
            fs::read(out_8t.join("train.jsonl")).unwrap()
        );
        assert_eq!(
            fs::read(out_1t.join("val.jsonl")).unwrap(),
            fs::read(out_8t.join("val.jsonl")).unwrap()
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
