//! Unicode & whitespace normalization tailored for Japanese/English/Code LLM corpora.
//!
//! Notably, [`NormMode::Safe`] folds fullwidth ASCII (`Ａ-Ｚ０-９`) and halfwidth katakana
//! (`ｱ-ﾝ` + `ﾞ`/`ﾟ`) while **preserving CJK variant kanji** (e.g. `﨑`, `髙`, `邊`) so that
//! `combu-tokenizer`'s `Combu-Glyph` variant-tying basis remains intact.

/// Controls how aggressively Unicode characters are normalized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormMode {
    /// Only normalize CRLF -> LF and remove control/zero-width characters.
    /// Recommended for strict source-code corpora.
    Raw,
    /// Fullwidth ASCII -> halfwidth, halfwidth katakana -> fullwidth (with voiced marks),
    /// ideographic space -> ASCII space, control/zero-width removal, while preserving
    /// CJK variant/compatibility kanji for `Combu-Glyph`.
    Safe,
    /// Like `Safe`, plus common typography/ligature folding (`ﬁ`->`fi`, smart quotes -> ASCII,
    /// dash unification, circled digits).
    Compat,
}

impl NormMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "raw" => Ok(Self::Raw),
            "safe" => Ok(Self::Safe),
            "compat" | "nfkc" => Ok(Self::Compat),
            other => Err(format!(
                "unknown norm mode '{other}' (expected: raw, safe, compat)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Safe => "safe",
            Self::Compat => "compat",
        }
    }
}

/// Normalize text according to `mode`, trimming outer whitespace and collapsing excessive blank lines.
pub fn normalize_text(input: &str, mode: NormMode) -> String {
    if input.is_ascii() {
        return normalize_ascii(input, mode);
    }
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    let mut prev_was_space = false;
    let mut consecutive_newlines = 0usize;

    while let Some(ch) = chars.next() {
        // Normalize CRLF / CR -> LF
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            if !out.is_empty() && consecutive_newlines < 2 {
                if out.ends_with(' ') {
                    out.pop();
                }
                out.push('\n');
                consecutive_newlines += 1;
            }
            prev_was_space = false;
            continue;
        }
        if ch == '\n' {
            if !out.is_empty() && consecutive_newlines < 2 {
                if out.ends_with(' ') {
                    out.pop();
                }
                out.push('\n');
                consecutive_newlines += 1;
            }
            prev_was_space = false;
            continue;
        }

        // Drop control chars (except \t) and zero-width / BOM / replacement garbage
        if is_drop_char(ch) {
            continue;
        }

        if mode == NormMode::Raw {
            out.push(ch);
            consecutive_newlines = 0;
            continue;
        }

        // Normalize spaces (NBSP, ideographic space U+3000, thin spaces) -> ASCII space
        if is_unicode_space(ch) {
            if !out.is_empty() && !out.ends_with('\n') && !prev_was_space {
                out.push(' ');
                prev_was_space = true;
            }
            continue;
        }

        // Halfwidth Katakana -> Fullwidth Katakana (with dakuten/handakuten combining)
        if ('\u{FF61}'..='\u{FF9F}').contains(&ch) {
            let next = chars.peek().copied();
            let (mapped, consumed_next) = map_halfwidth_katakana(ch, next);
            if consumed_next {
                chars.next();
            }
            out.push(mapped);
            prev_was_space = false;
            consecutive_newlines = 0;
            continue;
        }

        // Fullwidth ASCII printable range U+FF01..=U+FF5E
        if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            let ascii = char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch);
            // Keep Japanese fullwidth parens/exclamation/question if followed/preceded by CJK?
            // In Safe mode, fold fullwidth alphanumeric & common ASCII symbols consistently
            // while keeping `！`, `？`, `（`, `）` only in JA punctuation if desired — here
            // folding alnum + ASCII symbols matches NFKC behavior cleanly for EN/JA mixed corpora.
            let mapped = if mode == NormMode::Safe
                && matches!(ch, '！' | '？' | '（' | '）' | '：' | '；')
            {
                ch
            } else {
                ascii
            };
            out.push(mapped);
            prev_was_space = false;
            consecutive_newlines = 0;
            continue;
        }

        if mode == NormMode::Compat {
            if let Some(folded) = fold_compat_str(ch) {
                out.push_str(folded);
                prev_was_space = false;
                consecutive_newlines = 0;
                continue;
            }
        }

        if ch == ' ' || ch == '\t' {
            if !out.is_empty() && !out.ends_with('\n') && !prev_was_space {
                out.push(if ch == '\t' { '\t' } else { ' ' });
                prev_was_space = ch == ' ';
            }
            continue;
        }

        out.push(ch);
        prev_was_space = false;
        consecutive_newlines = 0;
    }

    while out.ends_with('\n') || out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Fast byte-level ASCII normalization path (exact parity with the general Unicode path).
fn normalize_ascii(input: &str, mode: NormMode) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut prev_was_space = false;
    let mut consecutive_newlines = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        i += 1;
        if b == b'\r' {
            if i < bytes.len() && bytes[i] == b'\n' {
                i += 1;
            }
            if !out.is_empty() && consecutive_newlines < 2 {
                if out.last() == Some(&b' ') {
                    out.pop();
                }
                out.push(b'\n');
                consecutive_newlines += 1;
            }
            prev_was_space = false;
            continue;
        }
        if b == b'\n' {
            if !out.is_empty() && consecutive_newlines < 2 {
                if out.last() == Some(&b' ') {
                    out.pop();
                }
                out.push(b'\n');
                consecutive_newlines += 1;
            }
            prev_was_space = false;
            continue;
        }
        if (b < 0x20 && b != b'\t') || b == 0x7F {
            continue;
        }
        if mode == NormMode::Raw {
            out.push(b);
            consecutive_newlines = 0;
            continue;
        }
        if b == b' ' || b == b'\t' {
            if !out.is_empty() && out.last() != Some(&b'\n') && !prev_was_space {
                out.push(b);
                prev_was_space = b == b' ';
            }
            continue;
        }
        out.push(b);
        prev_was_space = false;
        consecutive_newlines = 0;
    }

    while matches!(out.last(), Some(b'\n' | b' ')) {
        out.pop();
    }
    // SAFETY: `out` only contains ASCII bytes copied from `input`.
    unsafe { String::from_utf8_unchecked(out) }
}

/// Aggressive canonical form used specifically for decontamination & near-dedup matching:
/// folds whitespace, lowercases ASCII, folds fullwidth ASCII/kana and smart punctuation.
pub fn canonical_for_match(input: &str) -> String {
    if input.is_ascii() {
        let bytes = input.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut prev_sp = false;
        for &b in bytes {
            if b.is_ascii_whitespace() {
                if !out.is_empty() && !prev_sp {
                    out.push(b' ');
                    prev_sp = true;
                }
            } else if b >= 0x20 && b != 0x7F {
                out.push(b.to_ascii_lowercase());
                prev_sp = false;
            }
        }
        if out.last() == Some(&b' ') {
            out.pop();
        }
        // SAFETY: `out` only contains valid ASCII bytes.
        return unsafe { String::from_utf8_unchecked(out) };
    }
    let norm = normalize_text(input, NormMode::Compat);
    let mut out = String::with_capacity(norm.len());
    let mut prev_sp = false;
    for ch in norm.chars() {
        if ch.is_whitespace() {
            if !out.is_empty() && !prev_sp {
                out.push(' ');
                prev_sp = true;
            }
        } else if ch.is_ascii() {
            out.push(ch.to_ascii_lowercase());
            prev_sp = false;
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_sp = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[inline]
fn is_drop_char(c: char) -> bool {
    let u = c as u32;
    if u < 0x20 && c != '\t' && c != '\n' && c != '\r' {
        return true;
    }
    matches!(
        u,
        0x7F
            | 0x0080..=0x009F
            | 0x00AD // soft hyphen
            | 0x200B..=0x200F // zero-width space / joiners / directional marks
            | 0x202A..=0x202E // bidi overrides
            | 0x2060..=0x2064 // word joiner / invisible ops
            | 0xFEFF // BOM
            | 0xFFFD // Unicode replacement char (mojibake marker)
    )
}

#[inline]
fn is_unicode_space(c: char) -> bool {
    matches!(
        c as u32,
        0x00A0 // NBSP
            | 0x1680
            | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000 // Ideographic space
    )
}

fn fold_compat_str(c: char) -> Option<&'static str> {
    Some(match c {
        'ﬁ' => "fi",
        'ﬂ' => "fl",
        'ﬀ' => "ff",
        'ﬃ' => "ffi",
        'ﬄ' => "ffl",
        '\u{2018}' | '\u{2019}' | '\u{2032}' => "'",
        '\u{201C}' | '\u{201D}' | '\u{2033}' => "\"",
        '\u{2013}' | '\u{2014}' | '\u{2212}' => "-",
        '\u{2026}' => "...",
        '〜' | '～' => "~",
        '①' => "1",
        '②' => "2",
        '③' => "3",
        '④' => "4",
        '⑤' => "5",
        '⑥' => "6",
        '⑦' => "7",
        '⑧' => "8",
        '⑨' => "9",
        '⑩' => "10",
        '㎡' => "m2",
        '㎞' => "km",
        '㎝' => "cm",
        '㎜' => "mm",
        '㎏' => "kg",
        '㏄' => "cc",
        _ => return None,
    })
}

fn map_halfwidth_katakana(ch: char, next: Option<char>) -> (char, bool) {
    let dakuten = next == Some('\u{FF9E}');
    let handakuten = next == Some('\u{FF9F}');

    if dakuten {
        let voiced = match ch {
            'ｶ' => Some('ガ'),
            'ｷ' => Some('ギ'),
            'ｸ' => Some('グ'),
            'ｹ' => Some('ゲ'),
            'ｺ' => Some('ゴ'),
            'ｻ' => Some('ザ'),
            'ｼ' => Some('ジ'),
            'ｽ' => Some('ズ'),
            'ｾ' => Some('ゼ'),
            'ｿ' => Some('ゾ'),
            'ﾀ' => Some('ダ'),
            'ﾁ' => Some('ヂ'),
            'ﾂ' => Some('ヅ'),
            'ﾃ' => Some('デ'),
            'ﾄ' => Some('ド'),
            'ﾊ' => Some('バ'),
            'ﾋ' => Some('ビ'),
            'ﾌ' => Some('ブ'),
            'ﾍ' => Some('ベ'),
            'ﾎ' => Some('ボ'),
            'ｳ' => Some('ヴ'),
            _ => None,
        };
        if let Some(v) = voiced {
            return (v, true);
        }
    }

    if handakuten {
        let semi = match ch {
            'ﾊ' => Some('パ'),
            'ﾋ' => Some('ピ'),
            'ﾌ' => Some('プ'),
            'ﾍ' => Some('ペ'),
            'ﾎ' => Some('ポ'),
            _ => None,
        };
        if let Some(v) = semi {
            return (v, true);
        }
    }

    let base = match ch {
        '｡' => '。',
        '｢' => '「',
        '｣' => '」',
        '､' => '、',
        '･' => '・',
        'ｦ' => 'ヲ',
        'ｧ' => 'ァ',
        'ｨ' => 'ィ',
        'ｩ' => 'ゥ',
        'ｪ' => 'ェ',
        'ｫ' => 'ォ',
        'ｬ' => 'ャ',
        'ｭ' => 'ュ',
        'ｮ' => 'ョ',
        'ｯ' => 'ッ',
        'ｰ' => 'ー',
        'ｱ' => 'ア',
        'ｲ' => 'イ',
        'ｳ' => 'ウ',
        'ｴ' => 'エ',
        'ｵ' => 'オ',
        'ｶ' => 'カ',
        'ｷ' => 'キ',
        'ｸ' => 'ク',
        'ｹ' => 'ケ',
        'ｺ' => 'コ',
        'ｻ' => 'サ',
        'ｼ' => 'シ',
        'ｽ' => 'ス',
        'ｾ' => 'セ',
        'ｿ' => 'ソ',
        'ﾀ' => 'タ',
        'ﾁ' => 'チ',
        'ﾂ' => 'ツ',
        'ﾃ' => 'テ',
        'ﾄ' => 'ト',
        'ﾅ' => 'ナ',
        'ﾆ' => 'ニ',
        'ﾇ' => 'ヌ',
        'ﾈ' => 'ネ',
        'ﾉ' => 'ノ',
        'ﾊ' => 'ハ',
        'ﾋ' => 'ヒ',
        'ﾌ' => 'フ',
        'ﾍ' => 'ヘ',
        'ﾎ' => 'ホ',
        'ﾏ' => 'マ',
        'ﾐ' => 'ミ',
        'ﾑ' => 'ム',
        'ﾒ' => 'メ',
        'ﾓ' => 'モ',
        'ﾔ' => 'ヤ',
        'ﾕ' => 'ユ',
        'ﾖ' => 'ヨ',
        'ﾗ' => 'ラ',
        'ﾘ' => 'リ',
        'ﾙ' => 'ル',
        'ﾚ' => 'レ',
        'ﾛ' => 'ロ',
        'ﾜ' => 'ワ',
        'ﾝ' => 'ン',
        'ﾞ' => '゛',
        'ﾟ' => '゜',
        _ => ch,
    };
    (base, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_mode_folds_hw_kana_and_preserves_variants() {
        let s = "\u{FEFF}Ｈｅｌｌｏ　ｶﾞｷﾞｸﾞｹﾞｺﾞ ﾊﾟﾋﾟﾌﾟﾍﾟﾎﾟ 﨑山髙橋\r\n\r\n\r\nテスト\u{200B}！";
        let got = normalize_text(s, NormMode::Safe);
        assert_eq!(got, "Hello ガギグゲゴ パピプペポ 﨑山髙橋\n\nテスト！");
    }

    #[test]
    fn compat_mode_folds_ligatures_and_quotes() {
        let s = "“ﬁne”—①②③";
        assert_eq!(normalize_text(s, NormMode::Compat), "\"fine\"-123");
    }
}
