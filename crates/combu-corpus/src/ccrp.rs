//! `CCRP v1` — Zero-Dependency (`std`-only) Universal Tokenizer-Agnostic Raw UTF-8 Corpus Pack (`*.ccrp`).
//!
//! Stores raw UTF-8 documents with O(1) random-access byte offsets and per-document source weights (`u8`),
//! allowing any tokenizer size (`ctok_8k..256k`, HF BPE, or byte/RGBA streams) to train directly from
//! a single shared corpus file without per-tokenizer repacking.

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::io::extract_jsonl_doc;

pub const CCRP_MAGIC: &[u8; 4] = b"CCRP";
pub const CCRP_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CcrpStats {
    pub n_docs: u64,
    pub text_bytes: u64,
    pub file_bytes: u64,
}

/// Streaming writer for `CCRP v1` universal raw UTF-8 corpora.
pub struct CcrpBuilder {
    offsets: Vec<u64>,
    weights: Vec<u8>,
    blob: Vec<u8>,
}

impl Default for CcrpBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl CcrpBuilder {
    pub fn new() -> Self {
        Self {
            offsets: vec![0u64],
            weights: Vec::new(),
            blob: Vec::new(),
        }
    }

    /// Append a UTF-8 document with source weight code (`1` = normal, `2` = high-priority; `0` skipped).
    pub fn push_doc(&mut self, text: &str, weight: u8) {
        if text.is_empty() || weight == 0 {
            return;
        }
        self.blob.extend_from_slice(text.as_bytes());
        self.offsets.push(self.blob.len() as u64);
        self.weights.push(weight);
    }

    pub fn write_to_path<P: AsRef<Path>>(&self, path: P) -> io::Result<CcrpStats> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let f = File::create(path.as_ref())?;
        let mut w = BufWriter::with_capacity(4 << 20, f);
        self.write_to(&mut w)
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<CcrpStats> {
        let n_docs = self.weights.len() as u64;
        let text_bytes = self.blob.len() as u64;
        w.write_all(CCRP_MAGIC)?;
        w.write_all(&CCRP_VERSION.to_le_bytes())?;
        w.write_all(&n_docs.to_le_bytes())?;
        w.write_all(&text_bytes.to_le_bytes())?;
        for &off in &self.offsets {
            w.write_all(&off.to_le_bytes())?;
        }
        w.write_all(&self.weights)?;
        w.write_all(&self.blob)?;
        w.flush()?;
        let file_bytes = 24 + (n_docs + 1) * 8 + n_docs + text_bytes;
        Ok(CcrpStats {
            n_docs,
            text_bytes,
            file_bytes,
        })
    }
}

/// Build a `CCRP v1` universal corpus from one or more JSONL/text files (`json_field`, e.g. `"text"`).
pub fn build_ccrp_from_jsonl<P: AsRef<Path>, Q: AsRef<Path>>(
    inputs: &[P],
    json_field: &str,
    default_weight: u8,
    out_path: Q,
) -> io::Result<CcrpStats> {
    let mut builder = CcrpBuilder::new();
    for inp in inputs {
        let f = File::open(inp.as_ref())?;
        let rdr = BufReader::with_capacity(1 << 20, f);
        for line in rdr.lines() {
            let Ok(l) = line else { continue };
            if l.is_empty() {
                continue;
            }
            if l.starts_with('{') {
                if let Some(doc) = extract_jsonl_doc(&l, json_field, false) {
                    builder.push_doc(&doc, default_weight);
                }
            } else {
                builder.push_doc(&l, default_weight);
            }
        }
    }
    builder.write_to_path(out_path)
}

/// Zero-dependency in-memory / byte-slice reader for `CCRP v1` corpora.
pub struct CcrpArchive {
    data: Vec<u8>,
    n_docs: usize,
    offsets_pos: usize,
    weights_pos: usize,
    blob_pos: usize,
    blob_len: usize,
}

impl CcrpArchive {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut data = Vec::new();
        File::open(path.as_ref())?.read_to_end(&mut data)?;
        Self::from_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> io::Result<Self> {
        if data.len() < 24 || &data[0..4] != CCRP_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid CCRP magic",
            ));
        }
        let ver = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if ver != CCRP_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported CCRP version {ver}"),
            ));
        }
        let n_docs = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let blob_len = u64::from_le_bytes(data[16..24].try_into().unwrap()) as usize;
        let offsets_pos = 24usize;
        let weights_pos = offsets_pos + (n_docs + 1) * 8;
        let blob_pos = weights_pos + n_docs;
        if data.len() < blob_pos + blob_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated CCRP archive",
            ));
        }
        Ok(Self {
            data,
            n_docs,
            offsets_pos,
            weights_pos,
            blob_pos,
            blob_len,
        })
    }

    pub fn n_docs(&self) -> usize {
        self.n_docs
    }

    pub fn text_bytes(&self) -> usize {
        self.blob_len
    }

    #[inline]
    pub fn doc_weight(&self, idx: usize) -> u8 {
        self.data[self.weights_pos + idx]
    }

    #[inline]
    pub fn doc_str(&self, idx: usize) -> &str {
        let p0 = self.offsets_pos + idx * 8;
        let o0 = u64::from_le_bytes(self.data[p0..p0 + 8].try_into().unwrap()) as usize;
        let o1 = u64::from_le_bytes(self.data[p0 + 8..p0 + 16].try_into().unwrap()) as usize;
        std::str::from_utf8(&self.data[self.blob_pos + o0..self.blob_pos + o1]).unwrap_or("")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ccrp_v1_roundtrip_zero_dep() {
        let mut b = CcrpBuilder::new();
        b.push_doc("日本語の汎用コーパス", 2);
        b.push_doc("Universal tokenizer-agnostic corpus.", 1);
        b.push_doc("ignored", 0);
        let mut bytes = Vec::new();
        let st = b.write_to(&mut bytes).unwrap();
        assert_eq!(st.n_docs, 2);

        let arc = CcrpArchive::from_bytes(bytes).unwrap();
        assert_eq!(arc.n_docs(), 2);
        assert_eq!(arc.doc_weight(0), 2);
        assert_eq!(arc.doc_weight(1), 1);
        assert_eq!(arc.doc_str(0), "日本語の汎用コーパス");
        assert_eq!(arc.doc_str(1), "Universal tokenizer-agnostic corpus.");
    }
}
