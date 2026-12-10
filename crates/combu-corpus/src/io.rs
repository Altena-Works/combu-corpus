//! Zero-dependency file discovery, `.txt`/`.jsonl` reading, JSON escaping/parsing,
//! sentence splitting (Combu IME), paragraph grouping (LLM pretraining), and manifest writing.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Recursively collect `.txt`, `.jsonl`, `.ndjson` files from a file, directory, or comma-separated list.
pub fn collect_input_files(spec: &str) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for part in spec.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let p = PathBuf::from(trimmed);
        if p.is_file() {
            files.push(p);
        } else if p.is_dir() {
            let mut stack = vec![p];
            while let Some(dir) = stack.pop() {
                if let Ok(rd) = fs::read_dir(&dir) {
                    for ent in rd.flatten() {
                        let ep = ent.path();
                        if ep.is_dir() {
                            stack.push(ep);
                        } else if let Some(ext) = ep.extension().and_then(|e| e.to_str()) {
                            if matches!(
                                ext.to_ascii_lowercase().as_str(),
                                "txt" | "jsonl" | "ndjson"
                            ) {
                                files.push(ep);
                            }
                        }
                    }
                }
            }
        }
    }
    files.sort();
    files
}

/// How raw `.txt` files should be segmented into documents before cleaning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxtSplitMode {
    /// Each non-empty line is a document (matches `pack_corpus_ctok` and line-oriented corpora).
    Lines,
    /// Blank-line-separated paragraphs are merged into single documents.
    Paragraphs,
    /// Entire `.txt` file is treated as one document.
    WholeFile,
}

impl TxtSplitMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "lines" | "line" => Ok(Self::Lines),
            "paragraphs" | "para" | "paragraph" => Ok(Self::Paragraphs),
            "whole" | "file" | "whole-file" => Ok(Self::WholeFile),
            other => Err(format!(
                "unknown txt-split mode '{other}' (expected: lines, paragraphs, whole)"
            )),
        }
    }
}

/// Stream raw documents out of a `.txt` or `.jsonl` file, invoking `on_doc` for each document.
pub fn stream_documents<F>(
    path: &Path,
    json_field: &str,
    join_lc_ex: bool,
    txt_mode: TxtSplitMode,
    mut on_doc: F,
) -> io::Result<u64>
where
    F: FnMut(String),
{
    let is_jsonl = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| matches!(e.to_ascii_lowercase().as_str(), "jsonl" | "ndjson"))
        .unwrap_or(false);

    if !is_jsonl && txt_mode == TxtSplitMode::WholeFile {
        let bytes = fs::read(path)?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if !text.trim().is_empty() {
            on_doc(text);
            return Ok(1);
        }
        return Ok(0);
    }

    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut raw_buf = Vec::with_capacity(4096);
    let key_pat = format!("\"{json_field}\"");
    let mut count = 0u64;
    let mut para_buf = String::new();

    loop {
        raw_buf.clear();
        let n = reader.read_until(b'\n', &mut raw_buf)?;
        if n == 0 {
            break;
        }
        let line_cow = String::from_utf8_lossy(&raw_buf);
        let line = line_cow.trim_end_matches(['\r', '\n']);

        if is_jsonl {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if join_lc_ex {
                let lc = extract_json_string_field(trimmed, "\"lc\"").unwrap_or_default();
                let ex = extract_json_string_field(trimmed, "\"ex\"").unwrap_or_default();
                let joined = format!("{lc}{ex}");
                if !joined.is_empty() {
                    on_doc(joined);
                    count += 1;
                }
            } else if let Some(val) = extract_json_string_field(trimmed, &key_pat) {
                on_doc(val);
                count += 1;
            }
        } else {
            match txt_mode {
                TxtSplitMode::Lines => {
                    if !line.trim().is_empty() {
                        on_doc(line.to_string());
                        count += 1;
                    }
                }
                TxtSplitMode::Paragraphs => {
                    if line.trim().is_empty() {
                        if !para_buf.is_empty() {
                            let doc = std::mem::take(&mut para_buf);
                            on_doc(doc);
                            count += 1;
                        }
                    } else {
                        if !para_buf.is_empty() {
                            para_buf.push('\n');
                        }
                        para_buf.push_str(line);
                    }
                }
                TxtSplitMode::WholeFile => unreachable!(),
            }
        }
    }

    if !para_buf.is_empty() {
        on_doc(para_buf);
        count += 1;
    }

    Ok(count)
}

/// Split Japanese/multilingual prose into sentences on `。`, `！`, `？`, carrying rolling `left_context`.
pub fn split_ja_sentences_with_context(text: &str, max_lc_chars: usize) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut prev_ctx = String::new();
    let mut cur = String::new();

    for ch in text.chars() {
        if ch == '\n' {
            let s = cur.trim();
            if !s.is_empty() {
                out.push((tail_chars(&prev_ctx, max_lc_chars), s.to_string()));
                prev_ctx.push_str(s);
                prev_ctx = tail_chars(&prev_ctx, max_lc_chars * 2);
            }
            cur.clear();
            continue;
        }
        cur.push(ch);
        if matches!(ch, '。' | '！' | '？') {
            let s = cur.trim();
            if !s.is_empty() {
                out.push((tail_chars(&prev_ctx, max_lc_chars), s.to_string()));
                prev_ctx.push_str(s);
                prev_ctx = tail_chars(&prev_ctx, max_lc_chars * 2);
            }
            cur.clear();
        }
    }

    let rem = cur.trim();
    if !rem.is_empty() {
        out.push((tail_chars(&prev_ctx, max_lc_chars), rem.to_string()));
    }
    out
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_string();
    }
    s.chars().skip(total - max_chars).collect()
}

/// Write a single JSONL record `{"text":"...","lang":"...","src":"..."}` (plus optional `lc`/`ex`).
pub fn write_jsonl_record<W: Write>(
    w: &mut W,
    text: &str,
    lang: &str,
    src: &str,
    ime_pair: Option<(&str, &str)>,
) -> io::Result<()> {
    w.write_all(b"{\"text\":\"")?;
    write_json_escaped(w, text)?;
    w.write_all(b"\",\"lang\":\"")?;
    write_json_escaped(w, lang)?;
    w.write_all(b"\",\"src\":\"")?;
    write_json_escaped(w, src)?;
    if let Some((lc, ex)) = ime_pair {
        w.write_all(b"\",\"lc\":\"")?;
        write_json_escaped(w, lc)?;
        w.write_all(b"\",\"ex\":\"")?;
        write_json_escaped(w, ex)?;
    }
    w.write_all(b"\"}\n")
}

pub fn write_json_escaped<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    for ch in s.chars() {
        match ch {
            '"' => w.write_all(b"\\\"")?,
            '\\' => w.write_all(b"\\\\")?,
            '\n' => w.write_all(b"\\n")?,
            '\r' => w.write_all(b"\\r")?,
            '\t' => w.write_all(b"\\t")?,
            c if (c as u32) < 0x20 => {
                write!(w, "\\u{:04x}", c as u32)?;
            }
            c => {
                let mut buf = [0u8; 4];
                w.write_all(c.encode_utf8(&mut buf).as_bytes())?;
            }
        }
    }
    Ok(())
}

/// Fast zero-dependency JSON string field extractor (handles escapes & UTF-16 surrogates).
pub fn extract_json_string_field(line: &str, key_pattern: &str) -> Option<String> {
    let idx = line.find(key_pattern)?;
    parse_json_string_after(line, idx + key_pattern.len()).map(|(s, _)| s)
}

/// Extract all string values associated with `key_pattern` across a JSON document
/// (supports both `"key": "val"` and `"key": ["val1", "val2"]`, e.g. AJIMEE-Bench v2).
pub fn extract_all_json_strings_for_key(json: &str, key_pattern: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = json.as_bytes();
    let mut cursor = 0usize;

    while cursor < bytes.len() {
        while cursor < bytes.len() && !json.is_char_boundary(cursor) {
            cursor += 1;
        }
        let Some(rel) = json[cursor..].find(key_pattern) else {
            break;
        };
        let mut pos = cursor + rel + key_pattern.len();
        while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n' | b':') {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        if bytes[pos] == b'"' {
            if let Some((s, next_pos)) = parse_json_string_at(json, pos) {
                out.push(s);
                cursor = next_pos;
                continue;
            }
        } else if bytes[pos] == b'[' {
            pos += 1;
            while pos < bytes.len() {
                while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n' | b',')
                {
                    pos += 1;
                }
                if pos >= bytes.len() || bytes[pos] == b']' {
                    pos = (pos + 1).min(bytes.len());
                    break;
                }
                if bytes[pos] == b'"' {
                    if let Some((s, next_pos)) = parse_json_string_at(json, pos) {
                        out.push(s);
                        pos = next_pos;
                        continue;
                    }
                }
                pos += 1;
            }
            cursor = pos;
            continue;
        }
        cursor = pos + 1;
    }

    out
}

fn parse_json_string_after(s: &str, mut pos: usize) -> Option<(String, usize)> {
    let b = s.as_bytes();
    while pos < b.len() && matches!(b[pos], b' ' | b'\t' | b'\r' | b'\n' | b':') {
        pos += 1;
    }
    if pos >= b.len() || b[pos] != b'"' {
        return None;
    }
    parse_json_string_at(s, pos)
}

fn parse_json_string_at(s: &str, open_quote: usize) -> Option<(String, usize)> {
    let b = s.as_bytes();
    if open_quote >= b.len() || b[open_quote] != b'"' {
        return None;
    }
    let mut pos = open_quote + 1;
    let mut out = String::new();
    while pos < b.len() {
        let ch_b = b[pos];
        if ch_b == b'"' {
            return Some((out, pos + 1));
        }
        if ch_b == b'\\' && pos + 1 < b.len() {
            pos += 1;
            match b[pos] {
                b'"' => {
                    out.push('"');
                    pos += 1;
                }
                b'\\' => {
                    out.push('\\');
                    pos += 1;
                }
                b'/' => {
                    out.push('/');
                    pos += 1;
                }
                b'n' => {
                    out.push('\n');
                    pos += 1;
                }
                b'r' => {
                    out.push('\r');
                    pos += 1;
                }
                b't' => {
                    out.push('\t');
                    pos += 1;
                }
                b'b' => {
                    out.push('\u{0008}');
                    pos += 1;
                }
                b'f' => {
                    out.push('\u{000C}');
                    pos += 1;
                }
                b'u' if pos + 4 < b.len() => {
                    let hex = std::str::from_utf8(&b[pos + 1..pos + 5]).ok()?;
                    let u1 = u16::from_str_radix(hex, 16).ok()?;
                    pos += 5;
                    if (0xD800..=0xDBFF).contains(&u1)
                        && pos + 5 < b.len()
                        && b[pos] == b'\\'
                        && b[pos + 1] == b'u'
                    {
                        if let Ok(hex2) = std::str::from_utf8(&b[pos + 2..pos + 6]) {
                            if let Ok(u2) = u16::from_str_radix(hex2, 16) {
                                if (0xDC00..=0xDFFF).contains(&u2) {
                                    let cp = 0x10000
                                        + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                    if let Some(c) = char::from_u32(cp) {
                                        out.push(c);
                                        pos += 6;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                    if let Some(c) = char::from_u32(u1 as u32) {
                        out.push(c);
                    }
                }
                other => {
                    out.push(other as char);
                    pos += 1;
                }
            }
        } else {
            let start = pos;
            while pos < b.len() && b[pos] != b'"' && b[pos] != b'\\' {
                pos += 1;
            }
            if let Ok(slice) = std::str::from_utf8(&b[start..pos]) {
                out.push_str(slice);
            }
        }
    }
    None
}
