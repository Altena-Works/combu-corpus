//! Structural cleaning: boilerplate removal, HTML cleanup, Wikipedia markup stripping,
//! and optional PII redaction (email / IPv4 / phone).

/// Configuration for structural text cleaning.
#[derive(Clone, Debug)]
pub struct CleanConfig {
    /// Drop lines matching EN/JA web boilerplate (cookies, privacy policy, newsletter, 無断転載, etc.).
    pub remove_boilerplate: bool,
    /// Strip HTML tags (`<...>`) and decode common HTML entities (`&amp;`, `&lt;`, etc.).
    pub strip_html: bool,
    /// Strip Wikipedia headings/tables/categories/references and long parenthetical dumps (`（>=40 chars）`).
    pub wiki_clean: bool,
    /// Replace email addresses and IPv4 addresses with `[EMAIL]` / `[IP]`.
    pub redact_pii: bool,
    /// Remove URLs inline instead of rejecting the entire document in quality check.
    pub strip_urls: bool,
}

impl Default for CleanConfig {
    fn default() -> Self {
        Self {
            remove_boilerplate: true,
            strip_html: true,
            wiki_clean: false,
            redact_pii: false,
            strip_urls: false,
        }
    }
}

use std::borrow::Cow;

const BOILERPLATE_EN_ASCII: &[&[u8]] = &[
    b"cookie policy",
    b"cookies policy",
    b"accept cookies",
    b"we use cookies",
    b"privacy policy",
    b"all rights reserved",
    b"click here to subscribe",
    b"javascript is disabled",
    b"enable javascript",
    b"sign up for our newsletter",
    b"subscribe to our newsletter",
    b"terms of service",
    b"terms and conditions",
];

const BOILERPLATE_JA: &[&str] = &[
    "プライバシーポリシー",
    "個人情報保護方針",
    "無断転載を禁じます",
    "無断複製を禁じます",
    "お問い合わせはこちら",
    "会員登録はこちら",
    "新規会員登録",
    "ログインはこちら",
    "クッキーを使用",
];

const WIKI_SKIP_PREFIXES: &[&str] = &[
    "==",
    "|",
    "{|",
    "|}",
    "!",
    "*",
    "#",
    "Category:",
    "カテゴリ:",
    "File:",
    "ファイル:",
    "出典",
    "脚注",
    "参考文献",
    "外部リンク",
    "関連項目",
];

/// Apply structural cleaning passes to normalized text using zero-copy fast paths when clean.
pub fn clean_text(input: &str, cfg: &CleanConfig) -> String {
    let mut out = String::with_capacity(input.len());
    clean_text_into(input, cfg, &mut out);
    out
}

/// Apply structural cleaning passes directly into a reusable `String` buffer.
pub fn clean_text_into(input: &str, cfg: &CleanConfig, out: &mut String) {
    out.clear();
    out.reserve(input.len());

    // Single fast scan for `<` or `&` across the whole document so clean docs skip per-line scans.
    let doc_bytes = input.as_bytes();
    let doc_has_lt = cfg.strip_html && doc_bytes.contains(&b'<');
    let doc_has_amp = cfg.strip_html && doc_bytes.contains(&b'&');

    for raw_line in input.lines() {
        let base = raw_line.trim();
        if base.is_empty() {
            continue;
        }

        if cfg.wiki_clean && is_wiki_skip_line(base) {
            continue;
        }

        let mut line: Cow<'_, str> = Cow::Borrowed(base);

        if doc_has_lt && line.as_bytes().contains(&b'<') {
            line = Cow::Owned(strip_html_tags(&line));
        }
        if doc_has_amp && line.as_bytes().contains(&b'&') {
            line = Cow::Owned(decode_html_entities(&line));
        }

        if cfg.wiki_clean && line.contains('（') {
            line = Cow::Owned(strip_long_fullwidth_parens(&line, 40));
        }

        if cfg.strip_urls && count_urls(&line) > 0 {
            line = Cow::Owned(strip_urls_inline(&line));
        }

        if cfg.redact_pii && (line.as_bytes().contains(&b'@') || line.as_bytes().contains(&b'.')) {
            line = Cow::Owned(redact_pii_inline(&line));
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if cfg.remove_boilerplate && is_boilerplate_line(trimmed) {
            continue;
        }

        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(trimmed);
    }
}

fn is_wiki_skip_line(line: &str) -> bool {
    WIKI_SKIP_PREFIXES.iter().any(|p| line.starts_with(p))
}

#[inline]
fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    let n = needle_lower.len();
    if n == 0 || haystack.len() < n {
        return false;
    }
    let first = needle_lower[0];
    let first_up = first.to_ascii_uppercase();
    let end = haystack.len() - n;
    let mut i = 0usize;
    while i <= end {
        let b = haystack[i];
        if (b == first || b == first_up) && haystack[i..i + n].eq_ignore_ascii_case(needle_lower) {
            return true;
        }
        i += 1;
    }
    false
}

pub fn is_boilerplate_line(line: &str) -> bool {
    // Fast byte-length pre-check: > 780 UTF-8 bytes is always > 260 chars.
    if line.len() > 780 {
        return false;
    }
    if line.is_ascii() {
        if line.len() > 260 {
            return false;
        }
        let b = line.as_bytes();
        return BOILERPLATE_EN_ASCII
            .iter()
            .any(|pat| contains_ascii_ci(b, pat));
    }
    if line.chars().count() > 260 {
        return false;
    }
    let b = line.as_bytes();
    if BOILERPLATE_EN_ASCII
        .iter()
        .any(|pat| contains_ascii_ci(b, pat))
    {
        return true;
    }
    if BOILERPLATE_JA.iter().any(|pat| line.contains(pat)) {
        return true;
    }
    contains_ascii_ci(b, b"cookie") && line.contains("を使用")
}

/// Strip `<tag ...>` segments when they look like real HTML tags (opening `<[a-zA-Z/!]`).
pub fn strip_html_tags(s: &str) -> String {
    if !s.contains('<') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if next.is_ascii_alphabetic() || next == b'/' || next == b'!' {
                if let Some(close_rel) = bytes[i + 1..].iter().position(|&b| b == b'>') {
                    let close = i + 1 + close_rel;
                    // Guard against matching huge non-HTML `< ... >` math/code expressions
                    if close - i <= 256 {
                        i = close + 1;
                        if !out.ends_with(' ') && !out.is_empty() {
                            out.push(' ');
                        }
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn decode_html_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = bytes[i + 1..(i + 12).min(bytes.len())]
                .iter()
                .position(|&b| b == b';')
            {
                let ent = &s[i + 1..i + 1 + semi_rel];
                let decoded = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" | "#39" | "#x27" => Some('\''),
                    "nbsp" => Some(' '),
                    _ if ent.starts_with('#') => {
                        let num = if let Some(hex) =
                            ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X"))
                        {
                            u32::from_str_radix(hex, 16).ok()
                        } else {
                            ent[1..].parse::<u32>().ok()
                        };
                        num.and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(c) = decoded {
                    out.push(c);
                    i += semi_rel + 2;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Remove encyclopedic mega-parentheticals `（...）` exceeding `min_chars` (matching Combu Wiki cleaner).
pub fn strip_long_fullwidth_parens(s: &str, min_chars: usize) -> String {
    if !s.contains('（') {
        return s.to_string();
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '（' {
            if let Some(close_rel) = chars[i + 1..].iter().position(|&c| c == '）') {
                if close_rel >= min_chars {
                    i += close_rel + 2;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Count URL occurrences (`http://`, `https://`, `www.`) in `s` with zero allocations.
/// Scans for rare anchor bytes (`:` and `.`) instead of frequent `h`/`w` letters.
pub fn count_urls(s: &str) -> usize {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut count = 0usize;
    let mut i = 3usize;
    while i < len {
        let b = bytes[i];
        let matched = if b == b':' && i + 2 < len && bytes[i + 1] == b'/' && bytes[i + 2] == b'/' {
            (i >= 4 && bytes[i - 4..i].eq_ignore_ascii_case(b"http"))
                || (i >= 5 && bytes[i - 5..i].eq_ignore_ascii_case(b"https"))
        } else {
            b == b'.' && bytes[i - 3..i].eq_ignore_ascii_case(b"www")
        };
        if matched {
            count += 1;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    count
}

pub fn strip_urls_inline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (idx, tok) in s.split(' ').enumerate() {
        let low = tok.to_ascii_lowercase();
        if low.starts_with("http://") || low.starts_with("https://") || low.starts_with("www.") {
            continue;
        }
        if idx > 0 && !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

pub fn redact_pii_inline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (idx, tok) in s.split(' ').enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let clean_tok =
            tok.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ')' | '(' | '"' | '\''));
        if is_email_like(clean_tok) {
            out.push_str("[EMAIL]");
        } else if is_ipv4_like(clean_tok) {
            out.push_str("[IP]");
        } else {
            out.push_str(tok);
        }
    }
    out
}

fn is_email_like(tok: &str) -> bool {
    let Some((user, dom)) = tok.split_once('@') else {
        return false;
    };
    !user.is_empty()
        && !dom.is_empty()
        && dom.contains('.')
        && !dom.starts_with('.')
        && !dom.ends_with('.')
        && user
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
        && dom
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
}

fn is_ipv4_like(tok: &str) -> bool {
    let mut parts = tok.split('.');
    let mut count = 0;
    for p in &mut parts {
        if p.is_empty() || p.len() > 3 || p.parse::<u8>().is_err() {
            return false;
        }
        count += 1;
    }
    count == 4
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_boilerplate_html_and_pii() {
        let cfg = CleanConfig {
            remove_boilerplate: true,
            strip_html: true,
            wiki_clean: true,
            redact_pii: true,
            strip_urls: false,
        };
        let raw = "== 見出し ==\n<p>Contact user@example.com from 192.168.1.10 &amp; friends.</p>\nプライバシーポリシーはこちら\n無断転載を禁じます";
        let got = clean_text(raw, &cfg);
        assert_eq!(got, "Contact [EMAIL] from [IP] & friends.");
    }
}
