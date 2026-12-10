//! Deterministic hash-based Train/Val splitting and weighted curriculum / tokenizer-training mixing.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::io::write_json_escaped;
use crate::sha256::mix64;

/// Decide whether a unique document belongs to the held-out validation split.
/// Uses the post-dedup document SHA-256 prefix so split membership is 100% deterministic
/// and independent of input shard ordering.
pub fn is_val_doc(
    sha256_prefix: &[u8; 16],
    val_ratio: f64,
    val_count: u64,
    max_val_docs: Option<u64>,
) -> bool {
    if val_ratio <= 0.0 {
        return false;
    }
    if let Some(limit) = max_val_docs {
        if val_count >= limit {
            return false;
        }
    }
    let v = u64::from_le_bytes(sha256_prefix[..8].try_into().unwrap());
    let u = (v >> 11) as f64 / ((1u64 << 53) as f64);
    u < val_ratio
}

/// One weighted input source for [`mix_corpora`].
#[derive(Clone, Debug)]
pub struct MixSource {
    pub name: String,
    pub path: PathBuf,
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub struct MixConfig {
    pub sources: Vec<MixSource>,
    pub output_path: PathBuf,
    pub manifest_path: Option<PathBuf>,
    pub max_docs: Option<u64>,
    pub max_chars: Option<u64>,
    pub seed: u64,
    pub allow_epoch_wrap: bool,
}

#[derive(Clone, Debug)]
pub struct MixSourceStats {
    pub name: String,
    pub path: PathBuf,
    pub weight: f64,
    pub docs_emitted: u64,
    pub chars_emitted: u64,
    pub epochs: u64,
}

#[derive(Clone, Debug)]
pub struct MixReport {
    pub total_docs: u64,
    pub total_chars: u64,
    pub sources: Vec<MixSourceStats>,
}

/// Mix multiple cleaned `.jsonl` shards with deterministic weighted sampling.
/// Useful for both WSD curriculum stages (e.g. 40% EN + 20% JA + 25% Code + 15% Math)
/// and balanced vocabulary-training subsets for `ctok train`.
pub fn mix_corpora(cfg: &MixConfig) -> io::Result<MixReport> {
    if cfg.sources.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "at least one mix source is required",
        ));
    }
    let total_w: f64 = cfg.sources.iter().map(|s| s.weight.max(0.0)).sum();
    if total_w <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "sum of mix weights must be positive",
        ));
    }

    if let Some(parent) = cfg.output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    struct SourceReader {
        cfg: MixSource,
        reader: BufReader<File>,
        exhausted: bool,
        docs_emitted: u64,
        chars_emitted: u64,
        epochs: u64,
    }

    let mut readers: Vec<SourceReader> = Vec::with_capacity(cfg.sources.len());
    for src in &cfg.sources {
        let f = File::open(&src.path)?;
        readers.push(SourceReader {
            cfg: src.clone(),
            reader: BufReader::with_capacity(1024 * 1024, f),
            exhausted: false,
            docs_emitted: 0,
            chars_emitted: 0,
            epochs: 1,
        });
    }

    let mut out = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&cfg.output_path)?);
    let mut rng_state = cfg.seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut total_docs = 0u64;
    let mut total_chars = 0u64;
    let mut line_buf = String::with_capacity(4096);

    loop {
        if let Some(md) = cfg.max_docs {
            if total_docs >= md {
                break;
            }
        }
        if let Some(mc) = cfg.max_chars {
            if total_chars >= mc {
                break;
            }
        }

        let active_w: f64 = readers
            .iter()
            .filter(|r| !r.exhausted)
            .map(|r| r.cfg.weight.max(0.0))
            .sum();
        if active_w <= 0.0 {
            break;
        }

        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let u = ((mix64(rng_state) >> 11) as f64 / ((1u64 << 53) as f64)) * active_w;
        let mut acc = 0.0;
        let mut chosen = 0usize;
        for (idx, r) in readers.iter().enumerate() {
            if r.exhausted {
                continue;
            }
            acc += r.cfg.weight.max(0.0);
            chosen = idx;
            if u <= acc {
                break;
            }
        }

        let sr = &mut readers[chosen];
        line_buf.clear();
        let mut n = sr.reader.read_line(&mut line_buf)?;
        if n == 0 {
            if cfg.allow_epoch_wrap && sr.docs_emitted > 0 {
                sr.reader = BufReader::with_capacity(1024 * 1024, File::open(&sr.cfg.path)?);
                sr.epochs += 1;
                n = sr.reader.read_line(&mut line_buf)?;
            }
            if n == 0 {
                sr.exhausted = true;
                continue;
            }
        }

        let trimmed = line_buf.trim();
        if trimmed.is_empty() {
            continue;
        }

        out.write_all(trimmed.as_bytes())?;
        out.write_all(b"\n")?;
        let chars = trimmed.chars().count() as u64;
        sr.docs_emitted += 1;
        sr.chars_emitted += chars;
        total_docs += 1;
        total_chars += chars;
    }

    out.flush()?;

    let report = MixReport {
        total_docs,
        total_chars,
        sources: readers
            .into_iter()
            .map(|r| MixSourceStats {
                name: r.cfg.name,
                path: r.cfg.path,
                weight: r.cfg.weight,
                docs_emitted: r.docs_emitted,
                chars_emitted: r.chars_emitted,
                epochs: r.epochs,
            })
            .collect(),
    };

    if let Some(mp) = &cfg.manifest_path {
        write_mix_manifest(mp, cfg, &report)?;
    }

    Ok(report)
}

fn write_mix_manifest(path: &Path, cfg: &MixConfig, report: &MixReport) -> io::Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    writeln!(f, "{{")?;
    write!(f, "  \"output\": \"")?;
    write_json_escaped(&mut f, &cfg.output_path.display().to_string())?;
    writeln!(f, "\",")?;
    writeln!(f, "  \"seed\": {},", cfg.seed)?;
    writeln!(f, "  \"total_docs\": {},", report.total_docs)?;
    writeln!(f, "  \"total_chars\": {},", report.total_chars)?;
    writeln!(f, "  \"sources\": [")?;
    for (i, s) in report.sources.iter().enumerate() {
        let comma = if i + 1 < report.sources.len() {
            ","
        } else {
            ""
        };
        let share = if report.total_docs > 0 {
            s.docs_emitted as f64 / report.total_docs as f64
        } else {
            0.0
        };
        write!(f, "    {{\"name\": \"")?;
        write_json_escaped(&mut f, &s.name)?;
        write!(f, "\", \"path\": \"")?;
        write_json_escaped(&mut f, &s.path.display().to_string())?;
        writeln!(
            f,
            "\", \"target_weight\": {:.4}, \"actual_doc_share\": {:.4}, \"docs\": {}, \"chars\": {}, \"epochs\": {}}}{comma}",
            s.weight, share, s.docs_emitted, s.chars_emitted, s.epochs
        )?;
    }
    writeln!(f, "  ]")?;
    writeln!(f, "}}")?;
    f.flush()
}
