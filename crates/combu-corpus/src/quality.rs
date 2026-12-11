//! Language detection and domain-aware quality gates for text corpora.

use crate::clean::count_urls;
use crate::sha256::mix64;

/// Coarse language / domain classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DocLang {
    Ja,
    En,
    Code,
    Other,
}

impl DocLang {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ja => "ja",
            Self::En => "en",
            Self::Code => "code",
            Self::Other => "other",
        }
    }
}

/// Built-in quality filter profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityProfile {
    /// Detect JA vs EN vs Code automatically and apply the matching thresholds.
    Auto,
    /// High-density English / multilingual prose (`min=200`, `max=40000`, `rep8<=0.25`).
    GeneralEn,
    /// High-density Japanese prose (`min=40`, `max=8000`, `ja>=0.35`, `rep6<=0.25`).
    GeneralJa,
    /// Strict short Japanese sentences (`min=8`, `max=240`, `ja>=0.68`, `ascii<=0.22`, no URLs).
    ShortJa,
    /// Source code & math documents (relaxed symbol ratio up to `0.55`).
    Code,
}

impl QualityProfile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "general-en" | "en" => Ok(Self::GeneralEn),
            "general-ja" | "ja" => Ok(Self::GeneralJa),
            "short-ja" | "ime-ja" => Ok(Self::ShortJa),
            "code" => Ok(Self::Code),
            other => Err(format!(
                "unknown quality profile '{other}' (expected: auto, general-en, general-ja, short-ja, code)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::GeneralEn => "general-en",
            Self::GeneralJa => "general-ja",
            Self::ShortJa => "short-ja",
            Self::Code => "code",
        }
    }
}

/// Customizable thresholds overriding a [`QualityProfile`].
#[derive(Clone, Debug)]
pub struct QualityConfig {
    pub profile: QualityProfile,
    pub min_chars: Option<usize>,
    pub max_chars: Option<usize>,
    pub max_rep_ratio: Option<f32>,
    pub max_symbol_ratio: Option<f32>,
    pub min_ja_ratio: Option<f32>,
    pub require_kanji: bool,
    pub drop_if_has_url: Option<bool>,
    pub max_char_run: usize,
}

impl Default for QualityConfig {
    fn default() -> Self {
        Self {
            profile: QualityProfile::Auto,
            min_chars: None,
            max_chars: None,
            max_rep_ratio: None,
            max_symbol_ratio: None,
            min_ja_ratio: None,
            require_kanji: false,
            drop_if_has_url: None,
            max_char_run: 5,
        }
    }
}

/// Exact reason a document was rejected by the quality gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RejectReason {
    Empty,
    TooShort,
    TooLong,
    LowJaRatio,
    HighAsciiRatio,
    NoKanji,
    HasUrl,
    UrlSpam,
    HighSymbol,
    RepeatedRun,
    HighRepetition,
}

impl RejectReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::TooShort => "too_short",
            Self::TooLong => "too_long",
            Self::LowJaRatio => "low_ja_ratio",
            Self::HighAsciiRatio => "high_ascii_ratio",
            Self::NoKanji => "no_kanji",
            Self::HasUrl => "has_url",
            Self::UrlSpam => "url_spam",
            Self::HighSymbol => "high_symbol",
            Self::RepeatedRun => "repeated_run",
            Self::HighRepetition => "high_repetition",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CharStats {
    pub total: usize,
    pub ja: usize,
    pub kanji: usize,
    pub ascii_alnum: usize,
    pub symbol: usize,
    pub max_run: usize,
}

#[inline]
pub fn is_kanji(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2CEAF).contains(&cp)
        || matches!(c, '々' | '〆' | 'ヵ' | 'ヶ')
}

#[inline]
pub fn is_ja_char(c: char) -> bool {
    let cp = c as u32;
    (0x3040..=0x30FF).contains(&cp)
        || is_kanji(c)
        || matches!(
            c,
            '、' | '。' | '「' | '」' | '・' | 'ー' | '！' | '？' | '（' | '）'
        )
}

pub fn analyze_chars(text: &str) -> CharStats {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut total = 0usize;
    let mut ja = 0usize;
    let mut kanji = 0usize;
    let mut ascii_alnum = 0usize;
    let mut symbol = 0usize;
    let mut prev: u32 = u32::MAX;
    let mut run = 0usize;
    let mut max_run = 0usize;
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b < 0x80 {
            i += 1;
            total += 1;
            let is_ws = b == b' ' || (0x09..=0x0D).contains(&b);
            if b.is_ascii_alphanumeric() {
                ascii_alnum += 1;
            } else if !is_ws {
                symbol += 1;
            }
            let cur = u32::from(b);
            if cur == prev && !is_ws {
                run += 1;
            } else {
                run = 1;
                prev = cur;
            }
            if run > max_run {
                max_run = run;
            }
        } else {
            let ch = text[i..].chars().next().unwrap();
            i += ch.len_utf8();
            total += 1;
            if is_kanji(ch) {
                kanji += 1;
                ja += 1;
            } else if is_ja_char(ch) {
                ja += 1;
            } else if !ch.is_alphanumeric() && !ch.is_whitespace() {
                symbol += 1;
            }
            let cur = ch as u32;
            if cur == prev && !ch.is_whitespace() {
                run += 1;
            } else {
                run = 1;
                prev = cur;
            }
            if run > max_run {
                max_run = run;
            }
        }
    }

    CharStats {
        total,
        ja,
        kanji,
        ascii_alnum,
        symbol,
        max_run,
    }
}

pub fn looks_like_code_or_math(text: &str) -> bool {
    const SIGNALS: &[&str] = &[
        "def ",
        "class ",
        "fn ",
        "pub fn ",
        "import ",
        "from ",
        "#include",
        "function ",
        "const ",
        "return ",
        "\\frac",
        "\\begin{",
        "equation",
        "theorem",
    ];
    SIGNALS.iter().any(|s| text.contains(s))
}

pub fn detect_lang(text: &str, stats: &CharStats) -> DocLang {
    if stats.total == 0 {
        return DocLang::Other;
    }
    let ja_ratio = stats.ja as f32 / stats.total as f32;
    let ascii_ratio = stats.ascii_alnum as f32 / stats.total as f32;
    if ja_ratio >= 0.25 {
        DocLang::Ja
    } else if (stats.symbol as f32 / stats.total as f32) >= 0.08 && looks_like_code_or_math(text) {
        DocLang::Code
    } else if ascii_ratio >= 0.50 {
        DocLang::En
    } else {
        DocLang::Other
    }
}

/// Zero-allocation stack open-addressing set (2048 slots = 16 KiB, L1-resident).
#[inline]
fn stack_set_insert(table: &mut [u64; 2048], val: u64) -> bool {
    let key = val | 1; // 0 is empty sentinel
    let mut slot = (key as usize) & 2047;
    loop {
        let cur = table[slot];
        if cur == 0 {
            table[slot] = key;
            return true;
        }
        if cur == key {
            return false;
        }
        slot = (slot + 1) & 2047;
    }
}

/// Fast O(1)-per-char rolling Rabin-Karp char N-gram repetition ratio (0.0 = all unique, 1.0 = completely repeated).
/// Samples up to `max_sample_chars` characters with stride 2 using zero heap allocations.
pub fn repetition_ngram_ratio(text: &str, n: usize, max_sample_chars: usize) -> f32 {
    const RK_BASE: u64 = 0x9E37_79B9_7F4A_7C15;
    if n == 0 {
        return 0.0;
    }
    let cap = max_sample_chars.min(2048);
    let b = text.as_bytes();
    // Fast ASCII check over just the sampled prefix (works even if a non-ASCII char occurs later in the doc!)
    let ascii_prefix = b[..b.len().min(cap)].is_ascii();
    if ascii_prefix {
        let len = b.len().min(cap);
        if len < n * 3 {
            return 0.0;
        }
        let total = (len - n) / 2 + 1;
        let mut table = [0u64; 2048];
        let mut unique = 0usize;
        let base_pow = RK_BASE.wrapping_pow(n as u32);
        let mut h: u64 = 0;
        for &ch in &b[..n] {
            h = h.wrapping_mul(RK_BASE).wrapping_add(u64::from(ch) + 1);
        }
        if stack_set_insert(&mut table, mix64(h)) {
            unique += 1;
        }
        for i in n..len {
            let c_out = u64::from(b[i - n]) + 1;
            let c_in = u64::from(b[i]) + 1;
            h = h
                .wrapping_mul(RK_BASE)
                .wrapping_add(c_in)
                .wrapping_sub(c_out.wrapping_mul(base_pow));
            if (i - n + 1) & 1 == 0 && stack_set_insert(&mut table, mix64(h)) {
                unique += 1;
            }
        }
        return 1.0 - (unique as f32 / total as f32);
    }

    let mut chars_buf = [0u32; 2048];
    let mut len = 0usize;
    let mut i = 0usize;
    while i < b.len() && len < cap {
        let byte = b[i];
        if byte < 0x80 {
            chars_buf[len] = u32::from(byte);
            len += 1;
            i += 1;
        } else {
            let ch = text[i..].chars().next().unwrap();
            chars_buf[len] = ch as u32;
            len += 1;
            i += ch.len_utf8();
        }
    }
    if len < n * 3 {
        return 0.0;
    }
    let total = (len - n) / 2 + 1;
    let mut table = [0u64; 2048];
    let mut unique = 0usize;
    let base_pow = RK_BASE.wrapping_pow(n as u32);
    let mut h: u64 = 0;
    for &c in &chars_buf[..n] {
        h = h.wrapping_mul(RK_BASE).wrapping_add(u64::from(c) + 1);
    }
    if stack_set_insert(&mut table, mix64(h)) {
        unique += 1;
    }
    for j in n..len {
        let c_out = u64::from(chars_buf[j - n]) + 1;
        let c_in = u64::from(chars_buf[j]) + 1;
        h = h
            .wrapping_mul(RK_BASE)
            .wrapping_add(c_in)
            .wrapping_sub(c_out.wrapping_mul(base_pow));
        if (j - n + 1) & 1 == 0 && stack_set_insert(&mut table, mix64(h)) {
            unique += 1;
        }
    }
    1.0 - (unique as f32 / total as f32)
}

/// Evaluate a cleaned document against `cfg`. Returns `Ok(detected_lang)` or `Err(RejectReason)`.
pub fn check_quality(text: &str, cfg: &QualityConfig) -> Result<DocLang, RejectReason> {
    let stats = analyze_chars(text);
    if stats.total == 0 {
        return Err(RejectReason::Empty);
    }

    let lang = detect_lang(text, &stats);
    let eff_profile = match cfg.profile {
        QualityProfile::Auto => match lang {
            DocLang::Ja => QualityProfile::GeneralJa,
            DocLang::Code => QualityProfile::Code,
            DocLang::En | DocLang::Other => QualityProfile::GeneralEn,
        },
        p => p,
    };

    let (def_min, def_max, def_rep_n, def_rep_max, def_sym_max, def_ja_min, def_drop_url) =
        match eff_profile {
            QualityProfile::GeneralEn | QualityProfile::Auto => {
                (200, 40_000, 8, 0.25, 0.25, 0.0, false)
            }
            QualityProfile::GeneralJa => (40, 8_000, 6, 0.25, 0.35, 0.35, true),
            QualityProfile::ShortJa => (8, 240, 6, 0.25, 0.30, 0.68, true),
            QualityProfile::Code => (60, 40_000, 8, 0.35, 0.55, 0.0, false),
        };

    let min_c = cfg.min_chars.unwrap_or(def_min);
    let max_c = cfg.max_chars.unwrap_or(def_max);
    if stats.total < min_c {
        return Err(RejectReason::TooShort);
    }
    if stats.total > max_c {
        return Err(RejectReason::TooLong);
    }

    let ja_ratio = stats.ja as f32 / stats.total as f32;
    let ja_min = cfg.min_ja_ratio.unwrap_or(def_ja_min);
    if ja_min > 0.0 && ja_ratio < ja_min {
        return Err(RejectReason::LowJaRatio);
    }

    if eff_profile == QualityProfile::ShortJa {
        let ascii_ratio = stats.ascii_alnum as f32 / stats.total as f32;
        if ascii_ratio > 0.22 {
            return Err(RejectReason::HighAsciiRatio);
        }
    }

    if cfg.require_kanji && stats.kanji == 0 {
        return Err(RejectReason::NoKanji);
    }

    let urls = count_urls(text);
    let drop_url = cfg.drop_if_has_url.unwrap_or(def_drop_url);
    if drop_url && urls > 0 {
        return Err(RejectReason::HasUrl);
    }
    if !drop_url && urls > 5 && (urls as f32) / ((stats.total as f32) / 500.0).max(1.0) > 1.5 {
        return Err(RejectReason::UrlSpam);
    }

    // Evaluate `looks_like_code_or_math` lazily ONLY when symbol ratio or char run exceeds prose limits!
    let sym_ratio = stats.symbol as f32 / stats.total as f32;
    let needs_code_check_for_sym = cfg.max_symbol_ratio.is_none() && sym_ratio > def_sym_max;
    let needs_code_check_for_run = cfg.max_char_run > 0 && stats.max_run >= cfg.max_char_run;
    let is_code_math = if eff_profile == QualityProfile::Code || lang == DocLang::Code {
        true
    } else if needs_code_check_for_sym || needs_code_check_for_run {
        looks_like_code_or_math(text)
    } else {
        false
    };

    let sym_max = cfg
        .max_symbol_ratio
        .unwrap_or(if is_code_math { 0.48 } else { def_sym_max });
    if sym_ratio > sym_max {
        return Err(RejectReason::HighSymbol);
    }

    // Repeated single-character run (e.g. `======` or `ああああああ`) unless code
    if !is_code_math && cfg.max_char_run > 0 && stats.max_run >= cfg.max_char_run {
        return Err(RejectReason::RepeatedRun);
    }

    let rep_max = cfg.max_rep_ratio.unwrap_or(def_rep_max);
    if repetition_ngram_ratio(text, def_rep_n, 2000) > rep_max {
        return Err(RejectReason::HighRepetition);
    }

    Ok(lang)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_gates_ja_en_code_and_rep() {
        let ja = "日本語の自然言語処理では、形態素解析やニューラル言語モデルを用いて高精度な変換を実現する。";
        assert_eq!(
            check_quality(ja, &QualityConfig::default()),
            Ok(DocLang::Ja)
        );

        let spam = "同じフレーズを何度も繰り返すスパム文章です。".repeat(12);
        assert_eq!(
            check_quality(&spam, &QualityConfig::default()),
            Err(RejectReason::HighRepetition)
        );

        let code = "fn add(a: i32, b: i32) -> i32 { let mut acc = a + b; for i in 0..10 { acc += i * 2; } return acc; }";
        let code_cfg = QualityConfig {
            profile: QualityProfile::Code,
            ..QualityConfig::default()
        };
        assert_eq!(check_quality(code, &code_cfg), Ok(DocLang::Code));
    }
}
