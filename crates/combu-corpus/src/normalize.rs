//! Unicode & whitespace normalization for Japanese, English, and source-code text corpora.
//!
//! Notably, [`NormMode::Safe`] folds fullwidth ASCII (`Ａ-Ｚ０-９`) and halfwidth katakana
//! (`ｱ-ﾝ` + `ﾞ`/`ﾟ`) while **preserving CJK variant/compatibility kanji** (e.g. `﨑`, `髙`, `邊`).

/// Controls how aggressively Unicode characters are normalized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormMode {
    /// Only normalize CRLF -> LF and remove control/zero-width characters.
    /// Recommended for strict source-code corpora.
    Raw,
    /// Fullwidth ASCII -> halfwidth, halfwidth katakana -> fullwidth (with voiced marks),
    /// ideographic space -> ASCII space, control/zero-width removal, while preserving
    /// CJK variant/compatibility kanji.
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
    let mut out = String::with_capacity(input.len());
    normalize_text_into(input, mode, &mut out);
    out
}

/// Normalize text directly into a reusable `String` buffer (zero per-document heap allocation).
/// Handles ASCII bytes `< 0x80` directly in a tight byte loop even inside mixed-UTF-8 documents.
pub fn normalize_text_into(input: &str, mode: NormMode, out: &mut String) {
    out.clear();
    let bytes = input.as_bytes();
    let len = bytes.len();
    out.reserve(len);
    let mut prev_was_space = false;
    let mut consecutive_newlines = 0usize;
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            // Fast run of normal printable non-space ASCII (0x21..=0x7E)
            if b > 0x20 && b < 0x7F {
                let start = i;
                i += 1;
                while i < len {
                    let c = bytes[i];
                    if c > 0x20 && c < 0x7F {
                        i += 1;
                    } else {
                        break;
                    }
                }
                // SAFETY: `bytes[start..i]` are all ASCII (0x21..=0x7E).
                out.push_str(unsafe { std::str::from_utf8_unchecked(&bytes[start..i]) });
                prev_was_space = false;
                consecutive_newlines = 0;
                continue;
            }
            i += 1;
            if b == b'\r' {
                if i < len && bytes[i] == b'\n' {
                    i += 1;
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
            if b == b'\n' {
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
            if (b < 0x20 && b != b'\t') || b == 0x7F {
                continue;
            }
            if mode == NormMode::Raw {
                out.push(b as char);
                consecutive_newlines = 0;
                continue;
            }
            // b == b' ' || b == b'\t'
            if !out.is_empty() && !out.ends_with('\n') && !prev_was_space {
                out.push(b as char);
                prev_was_space = b == b' ';
            }
            continue;
        }

        // Non-ASCII UTF-8 char
        let ch = input[i..].chars().next().unwrap();
        i += ch.len_utf8();

        if is_drop_char(ch) {
            continue;
        }
        if mode == NormMode::Raw {
            out.push(ch);
            consecutive_newlines = 0;
            continue;
        }
        if is_unicode_space(ch) {
            if !out.is_empty() && !out.ends_with('\n') && !prev_was_space {
                out.push(' ');
                prev_was_space = true;
            }
            continue;
        }
        if ('\u{FF61}'..='\u{FF9F}').contains(&ch) {
            let next = if i < len {
                input[i..].chars().next()
            } else {
                None
            };
            let (mapped, consumed_next) = map_halfwidth_katakana(ch, next);
            if consumed_next {
                if let Some(nc) = next {
                    i += nc.len_utf8();
                }
            }
            out.push(mapped);
            prev_was_space = false;
            consecutive_newlines = 0;
            continue;
        }
        if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            let ascii = char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch);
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
        out.push(ch);
        prev_was_space = false;
        consecutive_newlines = 0;
    }

    while out.ends_with('\n') || out.ends_with(' ') {
        out.pop();
    }
}

/// Aggressive canonical form used specifically for decontamination & near-dedup matching:
/// folds whitespace, lowercases ASCII, folds fullwidth ASCII/kana and smart punctuation.
pub fn canonical_for_match(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    canonical_for_match_into(input, &mut out);
    out
}

/// Single-pass fused canonicalization into a reusable `String` buffer (zero intermediate allocation).
/// Handles ASCII bytes `< 0x80` directly even when the document contains smart quotes or CJK chars.
pub fn canonical_for_match_into(input: &str, out: &mut String) {
    out.clear();
    let bytes = input.as_bytes();
    let len = bytes.len();
    out.reserve(len);
    let mut prev_sp = false;
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            if b > 0x20 && b < 0x7F {
                // Fast run of already-lowercase printable ASCII (common in EN prose!)
                if !b.is_ascii_uppercase() {
                    let start = i;
                    i += 1;
                    while i < len {
                        let c = bytes[i];
                        if c > 0x20 && c < 0x7F && !c.is_ascii_uppercase() {
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    // SAFETY: all bytes in `start..i` are printable non-uppercase ASCII.
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&bytes[start..i]) });
                } else {
                    out.push(b.to_ascii_lowercase() as char);
                    i += 1;
                }
                prev_sp = false;
                continue;
            }
            i += 1;
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') && !out.is_empty() && !prev_sp {
                out.push(' ');
                prev_sp = true;
            }
            // Other ASCII control chars (<0x20 or 0x7F) are dropped (exact parity with Compat norm).
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        i += ch.len_utf8();

        if is_drop_char(ch) {
            continue;
        }
        if is_unicode_space(ch) || ch.is_whitespace() {
            if !out.is_empty() && !prev_sp {
                out.push(' ');
                prev_sp = true;
            }
            continue;
        }
        if ('\u{FF61}'..='\u{FF9F}').contains(&ch) {
            let next = if i < len {
                input[i..].chars().next()
            } else {
                None
            };
            let (mapped, consumed_next) = map_halfwidth_katakana(ch, next);
            if consumed_next {
                if let Some(nc) = next {
                    i += nc.len_utf8();
                }
            }
            out.push(mapped);
            prev_sp = false;
            continue;
        }
        if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            let ascii = char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch);
            out.push(ascii.to_ascii_lowercase());
            prev_sp = false;
            continue;
        }
        if let Some(folded) = fold_compat_str(ch) {
            for fc in folded.chars() {
                for lc in fc.to_lowercase() {
                    out.push(lc);
                }
            }
            prev_sp = false;
            continue;
        }
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
        prev_sp = false;
    }

    if out.ends_with(' ') {
        out.pop();
    }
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
