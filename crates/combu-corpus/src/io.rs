//! Zero-dependency file discovery, `.txt`/`.jsonl` reading, JSON escaping/parsing,
//! sentence splitting with rolling left context, paragraph grouping, and manifest writing.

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
    /// Each non-empty line is a document.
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

/// Stream raw lines (without JSON unescaping) so parallel worker threads can parse JSONL concurrently.
pub fn stream_raw_jsonl_batches<F>(
    path: &Path,
    batch_size: usize,
    max_lines: Option<u64>,
    mut on_batch: F,
) -> io::Result<u64>
where
    F: FnMut(Vec<String>) -> io::Result<()>,
{
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut raw_buf = Vec::with_capacity(4096);
    let mut batch: Vec<String> = Vec::with_capacity(batch_size);
    let mut count = 0u64;

    loop {
        if let Some(lim) = max_lines {
            if count >= lim {
                break;
            }
        }
        raw_buf.clear();
        let n = reader.read_until(b'\n', &mut raw_buf)?;
        if n == 0 {
            break;
        }
        let line_str = match std::str::from_utf8(&raw_buf) {
            Ok(s) => s.trim_end_matches(['\r', '\n']).trim(),
            Err(_) => {
                let cow = String::from_utf8_lossy(&raw_buf);
                let trimmed = cow.trim_end_matches(['\r', '\n']).trim();
                if trimmed.is_empty() {
                    continue;
                }
                batch.push(trimmed.to_string());
                count += 1;
                if batch.len() >= batch_size {
                    on_batch(std::mem::replace(
                        &mut batch,
                        Vec::with_capacity(batch_size),
                    ))?;
                }
                continue;
            }
        };
        if line_str.is_empty() {
            continue;
        }
        batch.push(line_str.to_string());
        count += 1;
        if batch.len() >= batch_size {
            on_batch(std::mem::replace(
                &mut batch,
                Vec::with_capacity(batch_size),
            ))?;
        }
    }

    if !batch.is_empty() {
        on_batch(batch)?;
    }
    Ok(count)
}

/// Extract document text from a single raw JSONL line directly into a reusable `String` buffer.
/// Returns `true` if a non-empty document (or key match) was extracted.
#[inline]
pub fn extract_jsonl_doc_into(
    line: &str,
    key_pat: &str,
    join_lc_ex: bool,
    out: &mut String,
) -> bool {
    out.clear();
    if join_lc_ex {
        let mut lc_found = false;
        if let Some(idx) = line.find("\"lc\"") {
            if parse_json_string_after_into(line, idx + 4, out).is_some() {
                lc_found = true;
            }
        }
        let mut ex_buf = String::new();
        if let Some(idx) = line.find("\"ex\"") {
            if parse_json_string_after_into(line, idx + 4, &mut ex_buf).is_some() {
                out.push_str(&ex_buf);
                return !out.is_empty();
            }
        }
        lc_found && !out.is_empty()
    } else if let Some(idx) = line.find(key_pat) {
        parse_json_string_after_into(line, idx + key_pat.len(), out).is_some()
    } else {
        false
    }
}

/// Extract document text from a single raw JSONL line using `key_pat` (`"\"text\""`) or `lc+ex`.
#[inline]
pub fn extract_jsonl_doc(line: &str, key_pat: &str, join_lc_ex: bool) -> Option<String> {
    let mut out = String::new();
    if extract_jsonl_doc_into(line, key_pat, join_lc_ex, &mut out) {
        Some(out)
    } else {
        None
    }
}

/// Stream raw byte chunks (~`chunk_bytes` each, always ending cleanly on a `\n` boundary)
/// with zero per-line `String` allocations on the reader thread.
/// When `max_lines` is `Some(lim)`, counts non-empty lines and stops cleanly at `lim`.
pub fn stream_raw_byte_chunks<F>(
    path: &Path,
    chunk_bytes: usize,
    max_lines: Option<u64>,
    mut on_chunk: F,
) -> io::Result<()>
where
    F: FnMut(Vec<u8>) -> io::Result<()>,
{
    use std::io::Read;
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let target = chunk_bytes.max(64 * 1024);

    if let Some(lim) = max_lines {
        let mut count = 0u64;
        let mut chunk = Vec::with_capacity(target + 4096);
        let mut line_buf = Vec::with_capacity(4096);
        while count < lim {
            line_buf.clear();
            let n = reader.read_until(b'\n', &mut line_buf)?;
            if n == 0 {
                break;
            }
            if line_buf
                .iter()
                .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            {
                continue;
            }
            chunk.extend_from_slice(&line_buf);
            count += 1;
            if chunk.len() >= target {
                on_chunk(std::mem::replace(
                    &mut chunk,
                    Vec::with_capacity(target + 4096),
                ))?;
            }
        }
        if !chunk.is_empty() {
            on_chunk(chunk)?;
        }
        return Ok(());
    }

    loop {
        let mut chunk = vec![0u8; target];
        let mut filled = 0usize;
        while filled < target {
            let n = reader.read(&mut chunk[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            break;
        }
        chunk.truncate(filled);
        if chunk.last() != Some(&b'\n') {
            let _ = reader.read_until(b'\n', &mut chunk)?;
        }
        on_chunk(chunk)?;
    }
    Ok(())
}

/// Append a formatted escaped JSONL record directly into an existing byte buffer (zero per-doc alloc).
#[inline]
pub fn append_jsonl_record_bytes(
    out: &mut Vec<u8>,
    text: &str,
    lang: &str,
    src: &str,
    ime_pair: Option<(&str, &str)>,
) {
    out.extend_from_slice(b"{\"text\":\"");
    push_json_escaped_bytes(out, text);
    out.extend_from_slice(b"\",\"lang\":\"");
    push_json_escaped_bytes(out, lang);
    out.extend_from_slice(b"\",\"src\":\"");
    push_json_escaped_bytes(out, src);
    if let Some((lc, ex)) = ime_pair {
        out.extend_from_slice(b"\",\"lc\":\"");
        push_json_escaped_bytes(out, lc);
        out.extend_from_slice(b"\",\"ex\":\"");
        push_json_escaped_bytes(out, ex);
    }
    out.extend_from_slice(b"\"}\n");
}

/// Format a complete escaped JSONL record into a `Vec<u8>` (runs inside parallel workers).
pub fn format_jsonl_record_bytes(
    text: &str,
    lang: &str,
    src: &str,
    ime_pair: Option<(&str, &str)>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() + lang.len() + src.len() + 64);
    append_jsonl_record_bytes(&mut out, text, lang, src, ime_pair);
    out
}

/// SWAR 8-byte predicate: true if any byte in `w` is `< 0x20`, `== b'"'`, or `== b'\\'`.
#[inline]
fn swar_has_json_escape(w: u64) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const Q: u64 = LO * (b'"' as u64);
    const BS: u64 = LO * (b'\\' as u64);
    let has_ctrl = w.wrapping_sub(LO * 0x20) & !w & HI;
    let xq = w ^ Q;
    let has_q = xq.wrapping_sub(LO) & !xq & HI;
    let xb = w ^ BS;
    let has_b = xb.wrapping_sub(LO) & !xb & HI;
    (has_ctrl | has_q | has_b) != 0
}

/// SWAR 8-byte predicate: true if any byte in `w` is `== b'"'` or `== b'\\'`.
#[inline]
fn swar_has_quote_or_backslash(w: u64) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const Q: u64 = LO * (b'"' as u64);
    const BS: u64 = LO * (b'\\' as u64);
    let xq = w ^ Q;
    let has_q = xq.wrapping_sub(LO) & !xq & HI;
    let xb = w ^ BS;
    let has_b = xb.wrapping_sub(LO) & !xb & HI;
    (has_q | has_b) != 0
}

/// Slice-batched SWAR JSON string escaper appending directly into a byte buffer.
#[inline]
pub fn push_json_escaped_bytes(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    out.reserve(len + 16);
    let mut start = 0usize;
    let mut i = 0usize;
    while i < len {
        // Fast 8-byte SWAR scan skipping unescaped runs
        while i + 8 <= len {
            let w = u64::from_ne_bytes([
                bytes[i],
                bytes[i + 1],
                bytes[i + 2],
                bytes[i + 3],
                bytes[i + 4],
                bytes[i + 5],
                bytes[i + 6],
                bytes[i + 7],
            ]);
            if !swar_has_json_escape(w) {
                i += 8;
            } else {
                break;
            }
        }
        if i >= len {
            break;
        }
        let b = bytes[i];
        let esc: Option<&[u8]> = match b {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            0..=0x1F => None,
            _ => {
                i += 1;
                continue;
            }
        };
        if i > start {
            out.extend_from_slice(&bytes[start..i]);
        }
        if let Some(seq) = esc {
            out.extend_from_slice(seq);
        } else {
            let hex = b"0123456789abcdef";
            out.extend_from_slice(&[
                b'\\',
                b'u',
                b'0',
                b'0',
                hex[(b >> 4) as usize],
                hex[(b & 0xF) as usize],
            ]);
        }
        i += 1;
        start = i;
    }
    if start < len {
        out.extend_from_slice(&bytes[start..]);
    }
}

pub fn write_json_escaped<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let esc: Option<&[u8]> = match b {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            0..=0x1F => None,
            _ => {
                i += 1;
                continue;
            }
        };
        if i > start {
            w.write_all(&bytes[start..i])?;
        }
        if let Some(seq) = esc {
            w.write_all(seq)?;
        } else {
            write!(w, "\\u{:04x}", b)?;
        }
        i += 1;
        start = i;
    }
    if start < bytes.len() {
        w.write_all(&bytes[start..])?;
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

fn parse_json_string_after(s: &str, pos: usize) -> Option<(String, usize)> {
    let mut out = String::new();
    let next = parse_json_string_after_into(s, pos, &mut out)?;
    Some((out, next))
}

fn parse_json_string_after_into(s: &str, mut pos: usize, out: &mut String) -> Option<usize> {
    let b = s.as_bytes();
    while pos < b.len() && matches!(b[pos], b' ' | b'\t' | b'\r' | b'\n' | b':') {
        pos += 1;
    }
    if pos >= b.len() || b[pos] != b'"' {
        return None;
    }
    parse_json_string_at_into(s, pos, out)
}

fn parse_json_string_at(s: &str, open_quote: usize) -> Option<(String, usize)> {
    let mut out = String::new();
    let next = parse_json_string_at_into(s, open_quote, &mut out)?;
    Some((out, next))
}

fn parse_json_string_at_into(s: &str, open_quote: usize, out: &mut String) -> Option<usize> {
    out.clear();
    let b = s.as_bytes();
    let len = b.len();
    if open_quote >= len || b[open_quote] != b'"' {
        return None;
    }
    let mut pos = open_quote + 1;
    let mut run_start = pos;
    while pos < len {
        // Fast 8-byte SWAR scan skipping plain unescaped bytes
        while pos + 8 <= len {
            let w = u64::from_ne_bytes([
                b[pos],
                b[pos + 1],
                b[pos + 2],
                b[pos + 3],
                b[pos + 4],
                b[pos + 5],
                b[pos + 6],
                b[pos + 7],
            ]);
            if !swar_has_quote_or_backslash(w) {
                pos += 8;
            } else {
                break;
            }
        }
        if pos >= len {
            break;
        }
        let ch_b = b[pos];
        if ch_b == b'"' {
            if pos > run_start {
                out.push_str(&s[run_start..pos]);
            }
            return Some(pos + 1);
        }
        if ch_b == b'\\' && pos + 1 < len {
            if pos > run_start {
                out.push_str(&s[run_start..pos]);
            }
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
                b'u' if pos + 4 < len => {
                    if let Some(code) = s
                        .get(pos + 1..pos + 5)
                        .and_then(|hex| u16::from_str_radix(hex, 16).ok())
                    {
                        pos += 5;
                        // Handle UTF-16 surrogate pairs (\uD800..\uDBFF followed by \uDC00..\uDFFF)
                        if (0xD800..=0xDBFF).contains(&code)
                            && pos + 6 <= len
                            && b[pos] == b'\\'
                            && b[pos + 1] == b'u'
                        {
                            if let Some(low) = s
                                .get(pos + 2..pos + 6)
                                .and_then(|hex| u16::from_str_radix(hex, 16).ok())
                            {
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let cp = 0x10000
                                        + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(cp) {
                                        out.push(ch);
                                    }
                                    pos += 6;
                                    run_start = pos;
                                    continue;
                                }
                            }
                        }
                        if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    } else {
                        pos += 1;
                    }
                }
                _ => {
                    out.push(b[pos] as char);
                    pos += 1;
                }
            }
            run_start = pos;
            continue;
        }
        pos += 1;
    }
    None
}
