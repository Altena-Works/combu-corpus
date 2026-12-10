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

const BOILERPLATE_PATTERNS_LOWER: &[&str] = &[
    "cookie policy",
    "cookies policy",
    "accept cookies",
    "we use cookies",
    "privacy policy",
    "all rights reserved",
    "click here to subscribe",
    "javascript is disabled",
    "enable javascript",
    "sign up for our newsletter",
    "subscribe to our newsletter",
    "terms of service",
    "terms and conditions",
    "プライバシーポリシー",
    "個人情報保護方針",
    "無断転載を禁じます",
    "無断複製を禁じます",
    "お問い合わせはこちら",
    "会員登録はこちら",
    "新規会員登録",
    "ログインはこちら",
    "cookieを使用",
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

/// Apply structural cleaning passes to normalized text.
pub fn clean_text(input: &str, cfg: &CleanConfig) -> String {
    let mut kept_lines: Vec<String> = Vec::new();

    for raw_line in input.lines() {
        let mut line = raw_line.trim().to_string();
        if line.is_empty() {
            continue;
        }

        if cfg.wiki_clean && is_wiki_skip_line(&line) {
            continue;
        }

        if cfg.strip_html {
            line = decode_html_entities(&strip_html_tags(&line));
        }

        if cfg.wiki_clean {
            line = strip_long_fullwidth_parens(&line, 40);
        }

        if cfg.strip_urls {
            line = strip_urls_inline(&line);
        }

        if cfg.redact_pii {
            line = redact_pii_inline(&line);
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if cfg.remove_boilerplate && is_boilerplate_line(trimmed) {
            continue;
        }

        kept_lines.push(trimmed.to_string());
    }

    kept_lines.join("\n")
}

fn is_wiki_skip_line(line: &str) -> bool {
    WIKI_SKIP_PREFIXES.iter().any(|p| line.starts_with(p))
}

pub fn is_boilerplate_line(line: &str) -> bool {
    // Only test reasonably short lines as boilerplate so genuine articles discussing
    // "privacy policy" in a 500-char paragraph aren't dropped.
    if line.chars().count() > 260 {
        return false;
    }
    let lower = line.to_lowercase();
    BOILERPLATE_PATTERNS_LOWER
        .iter()
        .any(|pat| lower.contains(pat))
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

/// Count URL occurrences (`http://`, `https://`, `www.`) in `s`.
pub fn count_urls(s: &str) -> usize {
    let lower = s.to_ascii_lowercase();
    let mut count = 0usize;
    let bytes = lower.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"https://")
            || bytes[i..].starts_with(b"http://")
            || bytes[i..].starts_with(b"www.")
        {
            count += 1;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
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
