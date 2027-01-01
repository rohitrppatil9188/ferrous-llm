use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use crate::gguf::{GgufFile, GgufValue};

/// Pre-tokenization family matching `llama.cpp` `tokenizer.ggml.pre` metadata
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerKind {
    /// `qwen2`, `qwen3`: single-digit `\p{N}`, contractions `(?i:'s|...)`, `[^\r\n\p{L}\p{N}]?\p{L}+`
    Qwen2,
    /// `lfm2`, `llama3`, `llama-bpe`: 1..3-digit `\p{N}{1,3}`, same 7-branch automaton
    Llama3,
    /// `qwen35`, `qwen4`: single-digit `\p{N}`, includes Unicode combining marks `\p{M}` with letters
    Qwen35,
    /// `gpt-4o`, `llama4` (Phi-4-mini): o200k camelCase word split + attached contractions + `\p{N}{1,3}` + `[\r\n/]*`
    Gpt4o,
    /// `kimi-k2` (Moonlight-16B-A3B): Han CJK split + o200k non-Han words + `\p{N}{1,3}`
    KimiK2,
    /// `deepseek-llm` (DeepSeek-V2-Lite): crlf | `\s?[letters]+` | `\s?[punct]+` | `\s+$` | `[cjk]+` | `\p{N}+`
    DeepSeekLlm,
}

#[inline]
fn is_han(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F
    )
}

#[inline]
fn is_o200k_upper(ch: char, exclude_han: bool) -> bool {
    if exclude_han && is_han(ch) {
        return false;
    }
    is_unicode_mark(ch) || (ch.is_alphabetic() && !ch.is_lowercase())
}

#[inline]
fn is_o200k_lower(ch: char, exclude_han: bool) -> bool {
    if exclude_han && is_han(ch) {
        return false;
    }
    is_unicode_mark(ch) || (ch.is_alphabetic() && !ch.is_uppercase())
}

fn match_o200k_word(text: &str, start: usize, exclude_han: bool) -> usize {
    let n = text.len();
    if start >= n {
        return 0;
    }
    let ch = text[start..].chars().next().unwrap();
    let ch_len = ch.len_utf8();
    // Optional non-[\r\n\p{L}\p{N}] prefix
    let has_prefix = ch != '\r' && ch != '\n' && !ch.is_alphabetic() && !ch.is_numeric();
    let body_start = if has_prefix { start + ch_len } else { start };
    if body_start >= n {
        return 0;
    }
    let first_body = text[body_start..].chars().next().unwrap();
    if !is_o200k_upper(first_body, exclude_han) && !is_o200k_lower(first_body, exclude_han) {
        return 0;
    }
    // Branch A: [upper]* [lower]+  (greedy on upper as long as at least one lower follows; matches "camel", "Case", "HTTPServer")
    // Branch B: [upper]+ [lower]*  (matches "NASA", "USB", "A")
    let mut i = body_start;
    let mut saw_upper = false;
    let mut saw_lower = false;
    // Consume leading strict-upper (Lu) + shared (Lt/Lm/Lo/M)
    while i < n {
        let c = text[i..].chars().next().unwrap();
        let u = is_o200k_upper(c, exclude_han);
        let l = is_o200k_lower(c, exclude_han);
        if u && !l {
            // Strict uppercase: allowed only before any strict lowercase
            if saw_lower {
                break;
            }
            saw_upper = true;
            i += c.len_utf8();
        } else if l {
            // Lower or shared (Lm/Lo/M)
            if !u {
                saw_lower = true;
            } else {
                saw_upper = true;
            }
            i += c.len_utf8();
        } else {
            break;
        }
    }
    if i == body_start {
        return 0;
    }
    let _ = saw_upper;
    // Optional contraction attached: (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    let cl = match_contraction_ci(&text[i..]);
    (i + cl) - start
}

fn pretokenize_o200k(text: &str, is_kimi_k2: bool) -> Vec<&str> {
    let mut chunks = Vec::new();
    let n = text.len();
    let mut i = 0usize;
    while i < n {
        let start = i;
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        if is_kimi_k2 && is_han(ch) {
            i += ch_len;
            while i < n {
                let c2 = text[i..].chars().next().unwrap();
                if is_han(c2) {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        let wlen = match_o200k_word(text, i, is_kimi_k2);
        if wlen > 0 {
            i += wlen;
            chunks.push(&text[start..i]);
            continue;
        }

        // \p{N}{1,3}
        if ch.is_numeric() {
            i += ch_len;
            let mut cnt = 1usize;
            while i < n && cnt < 3 {
                let c2 = text[i..].chars().next().unwrap();
                if c2.is_numeric() {
                    i += c2.len_utf8();
                    cnt += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // <space>?[^\s\p{L}\p{N}]+[\r\n/]* (for gpt-4o) or [\r\n]* (for kimi-k2)
        let is_punct_c = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
        let punct_start = if ch == ' ' {
            let ni = i + 1;
            if ni < n && is_punct_c(text[ni..].chars().next().unwrap()) {
                Some(ni)
            } else {
                None
            }
        } else if is_punct_c(ch) {
            Some(i)
        } else {
            None
        };
        if let Some(ps) = punct_start {
            i = ps;
            while i < n {
                let c2 = text[i..].chars().next().unwrap();
                if is_punct_c(c2) {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            while i < n {
                let c2 = text[i..].chars().next().unwrap();
                if c2 == '\r' || c2 == '\n' || (!is_kimi_k2 && c2 == '/') {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // \s*[\r\n]+|\s+(?!\S)|\s+
        if ch.is_whitespace() {
            let mut j = i;
            let mut last_nl_end = 0usize;
            let mut prev_ws_start = i;
            let mut ws_count = 0usize;
            while j < n {
                let c2 = text[j..].chars().next().unwrap();
                if !c2.is_whitespace() {
                    break;
                }
                prev_ws_start = j;
                j += c2.len_utf8();
                ws_count += 1;
                if c2 == '\r' || c2 == '\n' {
                    last_nl_end = j;
                }
            }
            if last_nl_end > 0 {
                i = last_nl_end;
            } else if j == n {
                i = j;
            } else if ws_count > 1 {
                i = prev_ws_start;
            } else {
                i = j;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        i += ch_len;
        chunks.push(&text[start..i]);
    }
    chunks
}

fn is_ds_punct(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x21..=0x2F | 0x3A..=0x7E | 0xFF01..=0xFF0F | 0xFF1A..=0xFF5E | 0x2018..=0x201F | 0x3000..=0x3002
    )
}

fn is_ds_cjk(ch: char) -> bool {
    let cp = ch as u32;
    matches!(cp, 0x0800..=0x9FA5 | 0xAC00..=0xD7FF)
}

fn is_ds_letter(ch: char) -> bool {
    ch.is_alphabetic() && !is_ds_cjk(ch)
}

/// Exact sequential regex chain for `deepseek-llm` (`llama-vocab.cpp:447`):
/// 1. `[\r\n]`, 2. `\s?[letters]+`, 3. `\s?[punct]+`, 4. `\s+$`, 5. `[cjk]+`, 6. `\p{N}+`
fn pretokenize_deepseek_llm(text: &str) -> Vec<&str> {
    fn split_by<F: Fn(&str, usize) -> Option<usize>>(parts: Vec<&str>, matcher: F) -> Vec<&str> {
        let mut out = Vec::with_capacity(parts.len() * 2);
        for s in parts {
            let n = s.len();
            let mut i = 0usize;
            let mut last = 0usize;
            while i < n {
                if let Some(end) = matcher(s, i) {
                    if end > i {
                        if last < i {
                            out.push(&s[last..i]);
                        }
                        out.push(&s[i..end]);
                        i = end;
                        last = end;
                        continue;
                    }
                }
                i += s[i..].chars().next().unwrap().len_utf8();
            }
            if last < n {
                out.push(&s[last..n]);
            }
        }
        out
    }

    let mut parts = vec![text];
    // 1. [\r\n]
    parts = split_by(parts, |s, i| {
        let c = s[i..].chars().next().unwrap();
        if c == '\r' || c == '\n' { Some(i + 1) } else { None }
    });
    // 2. \s?[letters]+
    parts = split_by(parts, |s, i| {
        let n = s.len();
        let c0 = s[i..].chars().next().unwrap();
        let mut j = if c0.is_whitespace() { i + c0.len_utf8() } else { i };
        if j >= n || !is_ds_letter(s[j..].chars().next().unwrap()) {
            return None;
        }
        while j < n {
            let c = s[j..].chars().next().unwrap();
            if is_ds_letter(c) { j += c.len_utf8(); } else { break; }
        }
        Some(j)
    });
    // 3. \s?[punct]+ (note: only match ASCII punct / non-alnum subset since letters already split)
    parts = split_by(parts, |s, i| {
        let n = s.len();
        let c0 = s[i..].chars().next().unwrap();
        let mut j = if c0.is_whitespace() { i + c0.len_utf8() } else { i };
        let is_p = |c: char| is_ds_punct(c) && !is_ds_letter(c) && !c.is_numeric();
        if j >= n || !is_p(s[j..].chars().next().unwrap()) {
            return None;
        }
        while j < n {
            let c = s[j..].chars().next().unwrap();
            if is_p(c) { j += c.len_utf8(); } else { break; }
        }
        Some(j)
    });
    // 4. \s+$
    parts = split_by(parts, |s, i| {
        if !s[i..].chars().next().unwrap().is_whitespace() {
            return None;
        }
        if s[i..].chars().all(|c| c.is_whitespace()) {
            Some(s.len())
        } else {
            None
        }
    });
    // 5. [cjk]+
    parts = split_by(parts, |s, i| {
        let n = s.len();
        if !is_ds_cjk(s[i..].chars().next().unwrap()) {
            return None;
        }
        let mut j = i;
        while j < n {
            let c = s[j..].chars().next().unwrap();
            if is_ds_cjk(c) { j += c.len_utf8(); } else { break; }
        }
        Some(j)
    });
    // 6. \p{N}+
    parts = split_by(parts, |s, i| {
        let n = s.len();
        if !s[i..].chars().next().unwrap().is_numeric() {
            return None;
        }
        let mut j = i;
        while j < n {
            let c = s[j..].chars().next().unwrap();
            if c.is_numeric() { j += c.len_utf8(); } else { break; }
        }
        Some(j)
    });
    parts
}

#[inline]
fn is_unicode_mark(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0300..=0x036F // Combining Diacritical Marks
        | 0x0483..=0x0489 // Cyrillic combining marks
        | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7 // Hebrew marks
        | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 // Arabic marks
        | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963 // Devanagari marks
        | 0x1AB0..=0x1AFF // Combining Diacritical Marks Extended
        | 0x1DC0..=0x1DFF // Combining Diacritical Marks Supplement
        | 0x20D0..=0x20FF // Combining Diacritical Marks for Symbols
        | 0xFE00..=0xFE0F // Variation Selectors
        | 0xFE20..=0xFE2F // Combining Half Marks
    )
}

#[inline]
fn is_pre_letter(ch: char, include_marks: bool) -> bool {
    ch.is_alphabetic() || (include_marks && is_unicode_mark(ch))
}

#[inline]
fn match_contraction_ci(rest: &str) -> usize {
    let b = rest.as_bytes();
    if b.len() < 2 || b[0] != b'\'' {
        return 0;
    }
    let c1 = b[1].to_ascii_lowercase();
    if b.len() >= 3 {
        let c2 = b[2].to_ascii_lowercase();
        if (c1 == b'r' && c2 == b'e')
            || (c1 == b'v' && c2 == b'e')
            || (c1 == b'l' && c2 == b'l')
        {
            return 3;
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return 2;
    }
    0
}

/// Pure-Rust exact 7-branch pre-tokenizer matching `llama.cpp` `llama-vocab.cpp`:
/// - `Qwen2`:  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// - `Llama3`: same with `\p{N}{1,3}` (`lfm2`, `llama3`)
/// - `Qwen35`: same with `[\p{L}\p{M}]+` and `[^\s\p{L}\p{M}\p{N}]+` (`qwen35`, `qwen4`)
pub fn pretokenize_with_kind(text: &str, kind: PreTokenizerKind) -> Vec<&str> {
    match kind {
        PreTokenizerKind::Gpt4o => return pretokenize_o200k(text, false),
        PreTokenizerKind::KimiK2 => return pretokenize_o200k(text, true),
        PreTokenizerKind::DeepSeekLlm => return pretokenize_deepseek_llm(text),
        _ => {}
    }
    let max_digits = match kind {
        PreTokenizerKind::Llama3 => 3usize,
        PreTokenizerKind::Qwen2 | PreTokenizerKind::Qwen35 => 1usize,
        _ => 1usize,
    };
    let include_marks = matches!(kind, PreTokenizerKind::Qwen35);

    let mut chunks = Vec::new();
    let n = text.len();
    let mut i = 0usize;

    while i < n {
        let start = i;
        let rest = &text[i..];

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        let c_len = match_contraction_ci(rest);
        if c_len > 0 {
            i += c_len;
            chunks.push(&text[start..i]);
            continue;
        }

        let ch = rest.chars().next().unwrap();
        let ch_len = ch.len_utf8();

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ (or \p{L}+)
        if is_pre_letter(ch, include_marks) {
            i += ch_len;
            while i < n {
                let c2 = text[i..].chars().next().unwrap();
                if is_pre_letter(c2, include_marks) {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }
        if ch != '\r' && ch != '\n' && !ch.is_numeric() && !ch.is_alphabetic() {
            let next_i = i + ch_len;
            if next_i < n {
                let nc = text[next_i..].chars().next().unwrap();
                if is_pre_letter(nc, include_marks) {
                    i = next_i + nc.len_utf8();
                    while i < n {
                        let c2 = text[i..].chars().next().unwrap();
                        if is_pre_letter(c2, include_marks) {
                            i += c2.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
        }

        // Branch 3: \p{N}{1,max_digits}
        if ch.is_numeric() {
            i += ch_len;
            let mut cnt = 1usize;
            while i < n && cnt < max_digits {
                let c2 = text[i..].chars().next().unwrap();
                if c2.is_numeric() {
                    i += c2.len_utf8();
                    cnt += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Branch 4: <space>?[^\s\p{L}(\p{M})\p{N}]+[\r\n]*
        let is_punct_char = |c: char| !c.is_whitespace() && !is_pre_letter(c, include_marks) && !c.is_numeric();
        let punct_start = if ch == ' ' {
            let next_i = i + 1;
            if next_i < n {
                let nc = text[next_i..].chars().next().unwrap();
                if is_punct_char(nc) {
                    Some(next_i)
                } else {
                    None
                }
            } else {
                None
            }
        } else if is_punct_char(ch) {
            Some(i)
        } else {
            None
        };
        if let Some(ps) = punct_start {
            i = ps;
            while i < n {
                let c2 = text[i..].chars().next().unwrap();
                if is_punct_char(c2) {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            while i < n {
                let c2 = text[i..].chars().next().unwrap();
                if c2 == '\r' || c2 == '\n' {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.is_whitespace() {
            let mut j = i;
            let mut last_nl_end = 0usize;
            let mut prev_ws_start = i;
            let mut ws_count = 0usize;
            while j < n {
                let c2 = text[j..].chars().next().unwrap();
                if !c2.is_whitespace() {
                    break;
                }
                prev_ws_start = j;
                j += c2.len_utf8();
                ws_count += 1;
                if c2 == '\r' || c2 == '\n' {
                    last_nl_end = j;
                }
            }
            if last_nl_end > 0 {
                // Branch 5: \s*[\r\n]+
                i = last_nl_end;
            } else if j == n {
                // Branch 6: \s+(?!\S) at end of string
                i = j;
            } else if ws_count > 1 {
                // Branch 6: \s+(?!\S) before non-whitespace -> leave last whitespace char for next token
                i = prev_ws_start;
            } else {
                // Branch 7: single \s+
                i = j;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Unreachable fallback: advance 1 char safely
        i += ch_len;
        chunks.push(&text[start..i]);
    }

    chunks
}

#[derive(Clone, Copy)]
struct SpmSym {
    start: usize,
    len: usize,
    prev: i32,
    next: i32,
}

#[derive(Clone, Copy)]
struct SpmBigram {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl PartialEq for SpmBigram {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.left == other.left && self.right == other.right
    }
}
impl Eq for SpmBigram {}
impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher score first; tie-break by smaller `left`, then smaller `right` (consistent with Eq)
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
    }
}

/// Pure Rust Byte-Level BPE & SentencePiece (SPM) Tokenizer
/// Supports GPT-2/Qwen2/Qwen3/Qwen3.5/Qwen4/LFM2/Llama3/Phi-4/DeepSeek/Moonlight (BPE)
/// AND Gemma 2 / Gemma 3 / Llama 2 (SentencePiece `llama` model)!
pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub is_spm: bool,
    pub add_space_prefix: bool,
    pub byte_tokens: [u32; 256],
    pub unk_id: u32,
    pub special_tokens: Vec<(String, u32)>,
    special_first_byte: [bool; 256],
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub eot_ids: Vec<u32>,
    pub add_bos: bool,
    pub ignore_merges: bool,
    pub pre_kind: PreTokenizerKind,
    pub pre_name: String,
    pub arch: String,
    pub has_think_template: bool,
    pub is_mistral_inst: bool,
    pub is_kimi_chat: bool,
    pub is_ds_fullwidth_chat: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl Tokenizer {
    #[cfg(test)]
    pub fn new_for_test(
        vocab: Vec<String>,
        merges: Vec<(&str, &str)>,
        special_tokens: Vec<(&str, u32)>,
        bos_id: Option<u32>,
        eos_id: u32,
        add_bos: bool,
        ignore_merges: bool,
        pre_kind: PreTokenizerKind,
        arch: &str,
        has_think_template: bool,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, s) in vocab.iter().enumerate() {
            token_to_id.insert(s.clone(), i as u32);
        }
        let mut merge_map = HashMap::with_capacity(merges.len());
        for (r, (a, b)) in merges.into_iter().enumerate() {
            merge_map.insert((a.to_string(), b.to_string()), r);
        }
        let mut specials: Vec<(String, u32)> = special_tokens
            .into_iter()
            .map(|(s, id)| (s.to_string(), id))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut special_first_byte = [false; 256];
        for (s, _) in &specials {
            if let Some(&b0) = s.as_bytes().first() {
                special_first_byte[b0 as usize] = true;
            }
        }
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        Self {
            vocab,
            token_to_id,
            merges: merge_map,
            scores: Vec::new(),
            token_types: Vec::new(),
            is_spm: false,
            add_space_prefix: false,
            byte_tokens: [0; 256],
            unk_id: 0,
            special_tokens: specials,
            special_first_byte,
            bos_id,
            eos_id,
            eot_ids: vec![eos_id],
            add_bos,
            ignore_merges,
            pre_kind,
            pre_name: format!("{pre_kind:?}"),
            arch: arch.to_string(),
            has_think_template,
            is_mistral_inst: false,
            is_kimi_chat: false,
            is_ds_fullwidth_chat: false,
            byte_to_char,
            char_to_byte,
        }
    }

    #[cfg(test)]
    pub fn new_spm_for_test(
        vocab: Vec<String>,
        scores: Vec<f32>,
        token_types: Vec<i32>,
        bos_id: Option<u32>,
        eos_id: u32,
        add_bos: bool,
        add_space_prefix: bool,
        arch: &str,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut byte_tokens = [0u32; 256];
        let mut specials = Vec::new();
        for (i, s) in vocab.iter().enumerate() {
            token_to_id.insert(s.clone(), i as u32);
            let tt = token_types.get(i).copied().unwrap_or(1);
            if tt == 3 || tt == 4 {
                if !s.is_empty() {
                    specials.push((s.clone(), i as u32));
                }
            }
            if s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&s[3..5], 16) {
                    byte_tokens[b as usize] = i as u32;
                }
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut special_first_byte = [false; 256];
        for (s, _) in &specials {
            if let Some(&b0) = s.as_bytes().first() {
                special_first_byte[b0 as usize] = true;
            }
        }
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        Self {
            vocab,
            token_to_id,
            merges: HashMap::new(),
            scores,
            token_types,
            is_spm: true,
            add_space_prefix,
            byte_tokens,
            unk_id: 0,
            special_tokens: specials,
            special_first_byte,
            bos_id,
            eos_id,
            eot_ids: vec![eos_id],
            add_bos,
            ignore_merges: false,
            pre_kind: PreTokenizerKind::Qwen2,
            pre_name: "spm".to_string(),
            arch: arch.to_string(),
            has_think_template: false,
            is_mistral_inst: false,
            is_kimi_chat: false,
            is_ds_fullwidth_chat: false,
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::ArrStr(v)) => v.clone(),
            _ => return Err("GGUF missing tokenizer.ggml.tokens".into()),
        };

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), i as u32);
        }

        let mut merges = HashMap::new();
        if let Some(GgufValue::ArrStr(merge_list)) = gguf.metadata.get("tokenizer.ggml.merges") {
            merges.reserve(merge_list.len());
            for (rank, line) in merge_list.iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let tok_model = gguf.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let is_spm = tok_model == "llama";
        let scores = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(GgufValue::ArrF32(v)) => v.clone(),
            _ => Vec::new(),
        };
        let token_types = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(GgufValue::ArrI32(v)) => v.clone(),
            _ => Vec::new(),
        };
        let unk_id = gguf.get_u32("tokenizer.ggml.unknown_token_id").unwrap_or(0);
        let add_space_prefix = gguf.get_bool("tokenizer.ggml.add_space_prefix").unwrap_or(is_spm);

        let mut byte_tokens = [unk_id; 256];
        if is_spm {
            for (i, tok) in vocab.iter().enumerate() {
                let tt = token_types.get(i).copied().unwrap_or(1);
                if (tt == 6 || (tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>')))
                    && tok.len() == 6
                    && tok.starts_with("<0x")
                    && tok.ends_with('>')
                {
                    if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                        byte_tokens[b as usize] = i as u32;
                    }
                }
            }
        }

        // Collect control / user-defined special tokens for exact-match splitting before BPE/SPM
        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        if !token_types.is_empty() {
            for (i, &tt) in token_types.iter().enumerate() {
                // 3 = CONTROL, 4 = USER_DEFINED
                if (tt == 3 || tt == 4) && i < vocab.len() && !vocab[i].is_empty() {
                    special_tokens.push((vocab[i].clone(), i as u32));
                }
            }
        } else {
            for (i, tok) in vocab.iter().enumerate() {
                if (tok.starts_with("<|") && tok.ends_with("|>"))
                    || tok == "<s>"
                    || tok == "</s>"
                    || tok == "<bos>"
                    || tok == "<eos>"
                    || tok == "<start_of_turn>"
                    || tok == "<end_of_turn>"
                    || tok == "<think>"
                    || tok == "</think>"
                    || tok == "[INST]"
                    || tok == "[/INST]"
                {
                    special_tokens.push((tok.clone(), i as u32));
                }
            }
        }
        // Sort longest first for greedy exact matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut special_first_byte = [false; 256];
        for (st, _) in &special_tokens {
            if let Some(&b0) = st.as_bytes().first() {
                special_first_byte[b0 as usize] = true;
            }
        }

        let arch = gguf.arch().to_string();
        let pre_name = gguf.get_str("tokenizer.ggml.pre").unwrap_or("").to_string();
        let pre_kind = match pre_name.as_str() {
            "gpt-4o" | "llama4" => PreTokenizerKind::Gpt4o,
            "kimi-k2" => PreTokenizerKind::KimiK2,
            "deepseek-llm" => PreTokenizerKind::DeepSeekLlm,
            "lfm2" | "llama3" | "llama-bpe" | "llama-v3" => PreTokenizerKind::Llama3,
            "qwen35" | "qwen35moe" | "qwen4" => PreTokenizerKind::Qwen35,
            "qwen2" | "qwen3" => PreTokenizerKind::Qwen2,
            _ => match arch.as_str() {
                "lfm2moe" | "lfm2" | "llama" => PreTokenizerKind::Llama3,
                "phi3" => PreTokenizerKind::Gpt4o,
                "qwen35" | "qwen35moe" | "qwen4exp" => PreTokenizerKind::Qwen35,
                "deepseek2" => PreTokenizerKind::DeepSeekLlm,
                _ => PreTokenizerKind::Qwen2,
            },
        };
        let ignore_merges = matches!(pre_name.as_str(), "lfm2" | "qwen4");

        let bos_id = gguf.get_u32("tokenizer.ggml.bos_token_id");
        let eos_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(0);
        // Match llama.cpp defaults when tokenizer.ggml.add_bos_token is omitted:
        let default_add_bos = is_spm
            || matches!(pre_name.as_str(), "lfm2" | "llama3" | "llama-bpe" | "llama-v3")
            || matches!(arch.as_str(), "lfm2moe" | "lfm2" | "gemma2" | "gemma3");
        let add_bos = gguf.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(default_add_bos);

        let mut eot_ids = vec![eos_id];
        for stop_str in &[
            "<|im_end|>",
            "<|endoftext|>",
            "<|eot_id|>",
            "<|return|>",
            "<|end|>",
            "<end_of_turn>",
            "<eos>",
            "<｜end▁of▁sentence｜>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(*stop_str) {
                if !eot_ids.contains(&id) {
                    eot_ids.push(id);
                }
            }
        }

        let chat_tpl = gguf.get_str("tokenizer.chat_template").unwrap_or("");
        let has_think_template = chat_tpl.contains("enable_thinking");
        let is_mistral_inst = chat_tpl.contains("[INST]");
        let is_kimi_chat = chat_tpl.contains("<|im_middle|>");
        let is_ds_fullwidth_chat = chat_tpl.contains("<｜User｜>");

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            scores,
            token_types,
            is_spm,
            add_space_prefix,
            byte_tokens,
            unk_id,
            special_tokens,
            special_first_byte,
            bos_id,
            eos_id,
            eot_ids,
            add_bos,
            ignore_merges,
            pre_kind,
            pre_name,
            arch,
            has_think_template,
            is_mistral_inst,
            is_kimi_chat,
            is_ds_fullwidth_chat,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.eot_ids.contains(&id)
    }

    /// Format a user prompt with the model's exact official chat template (when `--chat` is enabled).
    /// Does NOT inject an unsolicited default system prompt (matching official Jinja / llama.cpp / Ollama).
    pub fn format_chat(&self, user_prompt: &str, system: Option<&str>) -> String {
        self.format_chat_ex(user_prompt, system, None)
    }

    pub fn format_chat_ex(&self, user_prompt: &str, system: Option<&str>, think: Option<bool>) -> String {
        let sys_opt = system.filter(|s| !s.is_empty());
        match self.arch.as_str() {
            "qwen4exp" => {
                // Official Qwen4 Jinja defaults `effort = 'high'` when `enable_thinking` is None/true,
                // and `effort = 'off'` when `enable_thinking` is false (`--no-think`).
                let effort = if think == Some(false) { "off" } else { "high" };
                let sys_block = if let Some(sys) = sys_opt {
                    format!(
                        "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>system\n{sys}<|im_end|>\n"
                    )
                } else {
                    format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n")
                };
                if effort == "off" {
                    format!("{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                } else {
                    format!("{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>")
                }
            }
            "qwen2" | "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" => {
                let sys_block = match sys_opt {
                    Some(sys) => format!("<|im_start|>system\n{sys}<|im_end|>\n"),
                    None => String::new(),
                };
                // Official Qwen3 / Qwen3.5 / Qwen3.6 Jinja: thinking is ON by default (None or Some(true)),
                // and suppressed ONLY when `enable_thinking` is explicitly false (`--no-think`).
                let suppress_think = (self.has_think_template || matches!(self.arch.as_str(), "qwen35" | "qwen35moe")) && think == Some(false);
                if suppress_think {
                    format!("{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                } else if self.arch == "qwen35moe" {
                    // Official Qwen3.5/3.6 MoE Jinja opens `<think>\n` on generation prompt
                    format!("{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")
                }
            }
            "gemma2" | "gemma3" => {
                let first_prefix = match sys_opt {
                    Some(sys) => format!("{sys}\n\n"),
                    None => String::new(),
                };
                format!("<bos><start_of_turn>user\n{first_prefix}{user_prompt}<end_of_turn>\n<start_of_turn>model\n")
            }
            "phi3" => {
                let sys_block = match sys_opt {
                    Some(sys) => format!("<|system|>{sys}<|end|>"),
                    None => String::new(),
                };
                format!("{sys_block}<|user|>{user_prompt}<|end|><|assistant|>")
            }
            "deepseek2" => {
                if self.is_kimi_chat {
                    let sys = sys_opt.unwrap_or("You are a helpful assistant");
                    format!("<|im_system|>system<|im_middle|>{sys}<|im_end|><|im_user|>user<|im_middle|>{user_prompt}<|im_end|><|im_assistant|>assistant<|im_middle|>")
                } else if self.is_ds_fullwidth_chat {
                    let sys_block = sys_opt.unwrap_or("");
                    format!("{sys_block}<｜User｜>{user_prompt}<｜Assistant｜>")
                } else {
                    let sys_block = match sys_opt {
                        Some(sys) => format!("{sys}\n\n"),
                        None => String::new(),
                    };
                    format!("{sys_block}User: {user_prompt}\n\nAssistant:")
                }
            }
            "lfm2moe" | "lfm2" => {
                // Official LFM2.5 Jinja starts with `{{- bos_token -}}` (encode deduplicates BOS).
                let bos_str = self
                    .bos_id
                    .and_then(|id| self.vocab.get(id as usize))
                    .map(|s| s.as_str())
                    .unwrap_or("");
                let sys_block = match sys_opt {
                    Some(sys) => format!("<|im_start|>system\n{sys}<|im_end|>\n"),
                    None => String::new(),
                };
                if think == Some(false) {
                    format!("{bos_str}{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
                } else {
                    format!("{bos_str}{sys_block}<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")
                }
            }
            "gpt-oss" => {
                let sys_block = match sys_opt {
                    Some(sys) => format!("<|start|>system<|message|>{sys}<|end|>"),
                    None => String::new(),
                };
                format!("{sys_block}<|start|>user<|message|>{user_prompt}<|end|><|start|>assistant<|channel|>final<|message|>")
            }
            "llama" => {
                if self.is_mistral_inst {
                    match sys_opt {
                        Some(sys) => format!("[INST]{sys}\n\n{user_prompt}[/INST]"),
                        None => format!("[INST]{user_prompt}[/INST]"),
                    }
                } else {
                    let sys_block = match sys_opt {
                        Some(sys) => format!("<|start_header_id|>system<|end_header_id|>\n\n{sys}<|eot_id|>"),
                        None => String::new(),
                    };
                    format!("<|begin_of_text|>{sys_block}<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
                }
            }
            _ => user_prompt.to_string(),
        }
    }

    /// Format a follow-up user turn appended directly onto an active multi-turn KV cache!
    pub fn format_chat_followup(&self, user_prompt: &str) -> String {
        self.format_chat_followup_ex(user_prompt, None)
    }

    pub fn format_chat_followup_ex(&self, user_prompt: &str, think: Option<bool>) -> String {
        match self.arch.as_str() {
            "qwen4exp" => {
                if think == Some(false) {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>")
                }
            }
            "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" => {
                let suppress_think = (self.has_think_template || matches!(self.arch.as_str(), "qwen35" | "qwen35moe")) && think == Some(false);
                if suppress_think {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                } else if self.arch == "qwen35moe" {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")
                }
            }
            "gemma2" | "gemma3" => {
                format!("<end_of_turn>\n<start_of_turn>user\n{user_prompt}<end_of_turn>\n<start_of_turn>model\n")
            }
            "phi3" => {
                format!("<|end|><|user|>{user_prompt}<|end|><|assistant|>")
            }
            "deepseek2" => {
                if self.is_kimi_chat {
                    format!("<|im_end|><|im_user|>user<|im_middle|>{user_prompt}<|im_end|><|im_assistant|>assistant<|im_middle|>")
                } else if self.is_ds_fullwidth_chat {
                    format!("<｜end▁of▁sentence｜><｜User｜>{user_prompt}<｜Assistant｜>")
                } else {
                    format!("<｜end▁of▁sentence｜>User: {user_prompt}\n\nAssistant:")
                }
            }
            "lfm2moe" | "lfm2" => {
                if think == Some(false) {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")
                }
            }
            "qwen2" => {
                format!("<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")
            }
            "gpt-oss" => {
                format!("<|end|><|start|>user<|message|>{user_prompt}<|end|><|start|>assistant<|channel|>final<|message|>")
            }
            "llama" => {
                if self.is_mistral_inst {
                    format!("</s>[INST]{user_prompt}[/INST]")
                } else {
                    format!("<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
                }
            }
            _ => format!("\nUser: {user_prompt}\nAssistant: "),
        }
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        // Convert raw UTF-8 bytes into GPT-2 unicode symbols
        let mut symbols: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        if symbols.is_empty() {
            return;
        }

        // Fast-path only when `ignore_merges` is enabled (matching llama.cpp `lfm2` & `qwen4`!)
        // or single-byte chunk (cannot merge further).
        if self.ignore_merges || symbols.len() == 1 {
            let whole: String = symbols.iter().map(|s| s.as_str()).collect();
            if let Some(&id) = self.token_to_id.get(&whole) {
                out.push(id);
                return;
            }
        }

        // Standard BPE merge loop (lowest rank pair merged first)
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", symbols[best_idx], symbols[best_idx + 1]);
            symbols[best_idx] = merged;
            symbols.remove(best_idx + 1);
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // Fallback: byte-by-byte
                for ch in sym.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn spm_encode_segment(&self, segment: &str, prepend_space: bool, out: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        // SentencePiece whitespace escaping: replace ASCII space ' ' with '\u{2581}' ('▁')
        let mut escaped = String::with_capacity(segment.len() * 2);
        if prepend_space && !segment.starts_with('\u{2581}') {
            escaped.push('\u{2581}');
        }
        for ch in segment.chars() {
            if ch == ' ' {
                escaped.push('\u{2581}');
            } else {
                escaped.push(ch);
            }
        }
        if escaped.is_empty() {
            return;
        }

        // Split into UTF-8 character symbols linked as a doubly-linked list
        let mut symbols: Vec<SpmSym> = Vec::new();
        let mut off = 0usize;
        while off < escaped.len() {
            let ch = escaped[off..].chars().next().unwrap();
            let clen = ch.len_utf8();
            let idx = symbols.len() as i32;
            let next = if off + clen == escaped.len() { -1 } else { idx + 1 };
            symbols.push(SpmSym {
                start: off,
                len: clen,
                prev: idx - 1,
                next,
            });
            off += clen;
        }

        let mut queue: BinaryHeap<SpmBigram> = BinaryHeap::new();
        let mut rev_merge: HashMap<String, ((usize, usize), (usize, usize))> = HashMap::new();

        let try_add = |left_i: i32,
                       right_i: i32,
                       symbols: &[SpmSym],
                       queue: &mut BinaryHeap<SpmBigram>,
                       rev_merge: &mut HashMap<String, ((usize, usize), (usize, usize))>| {
            if left_i < 0 || right_i < 0 {
                return;
            }
            let l = left_i as usize;
            let r = right_i as usize;
            let merged_len = symbols[l].len + symbols[r].len;
            let s = &escaped[symbols[l].start..symbols[l].start + merged_len];
            if let Some(&tok_id) = self.token_to_id.get(s) {
                let score = self.scores.get(tok_id as usize).copied().unwrap_or(0.0);
                queue.push(SpmBigram {
                    left: l,
                    right: r,
                    score,
                    size: merged_len,
                });
                rev_merge.insert(
                    s.to_string(),
                    ((symbols[l].start, symbols[l].len), (symbols[r].start, symbols[r].len)),
                );
            }
        };

        for i in 1..symbols.len() {
            try_add((i - 1) as i32, i as i32, &symbols, &mut queue, &mut rev_merge);
        }

        while let Some(bg) = queue.pop() {
            if symbols[bg.left].len == 0
                || symbols[bg.right].len == 0
                || symbols[bg.left].len + symbols[bg.right].len != bg.size
            {
                continue;
            }
            symbols[bg.left].len += symbols[bg.right].len;
            symbols[bg.right].len = 0;
            let r_next = symbols[bg.right].next;
            symbols[bg.left].next = r_next;
            if r_next >= 0 {
                symbols[r_next as usize].prev = bg.left as i32;
            }
            let l_prev = symbols[bg.left].prev;
            try_add(l_prev, bg.left as i32, &symbols, &mut queue, &mut rev_merge);
            try_add(bg.left as i32, r_next, &symbols, &mut queue, &mut rev_merge);
        }

        let mut cur = 0i32;
        while cur >= 0 {
            let sym = symbols[cur as usize];
            let mut todo = vec![(sym.start, sym.len)];
            while let Some((st, ln)) = todo.pop() {
                let s = &escaped[st..st + ln];
                if let Some(&id) = self.token_to_id.get(s) {
                    out.push(id);
                } else if let Some(&(left_span, right_span)) = rev_merge.get(s) {
                    todo.push(right_span);
                    todo.push(left_span);
                } else {
                    for &b in s.as_bytes() {
                        out.push(self.byte_tokens[b as usize]);
                    }
                }
            }
            cur = sym.next;
        }
    }

    fn encode_plain_segment(&self, seg: &str, is_first_plain: bool, out: &mut Vec<u32>) {
        if self.is_spm {
            self.spm_encode_segment(seg, self.add_space_prefix && is_first_plain, out);
        } else {
            for chunk in pretokenize_with_kind(seg, self.pre_kind) {
                self.bpe_encode_chunk(chunk, out);
            }
        }
    }

    pub fn encode(&self, text: &str, add_bos_override: Option<bool>) -> Vec<u32> {
        let mut ids = Vec::new();
        let should_add_bos = add_bos_override.unwrap_or(self.add_bos);
        if should_add_bos {
            if let Some(bos) = self.bos_id {
                let already_has_bos = self
                    .vocab
                    .get(bos as usize)
                    .map_or(false, |bs| !bs.is_empty() && text.starts_with(bs.as_str()));
                if !already_has_bos {
                    ids.push(bos);
                }
            }
        }

        // Split on special tokens first (longest-first greedy match)
        let mut pos = 0usize;
        let bytes = text.as_bytes();
        let mut plain_start = 0usize;
        let mut saw_any_plain = false;
        while pos < bytes.len() {
            let mut found_special: Option<(usize, u32)> = None;
            if self.special_first_byte[bytes[pos] as usize] {
                let rest = &text[pos..];
                for (st, id) in &self.special_tokens {
                    if rest.starts_with(st.as_str()) {
                        found_special = Some((st.len(), *id));
                        break;
                    }
                }
            }
            if let Some((slen, sid)) = found_special {
                if plain_start < pos {
                    self.encode_plain_segment(&text[plain_start..pos], !saw_any_plain, &mut ids);
                    saw_any_plain = true;
                }
                ids.push(sid);
                pos += slen;
                plain_start = pos;
            } else {
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            self.encode_plain_segment(&text[plain_start..], !saw_any_plain, &mut ids);
        }
        ids
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let idx = id as usize;
        if idx >= self.vocab.len() {
            return Vec::new();
        }
        let s = &self.vocab[idx];
        if self.is_spm {
            let tt = self.token_types.get(idx).copied().unwrap_or(1);
            if tt == 3 {
                // CONTROL token (<bos>, <eos>, <start_of_turn>, <end_of_turn>, etc.)
                return Vec::new();
            }
            if s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&s[3..5], 16) {
                    return vec![b];
                }
            }
            let mut out = Vec::with_capacity(s.len());
            for ch in s.chars() {
                if ch == '\u{2581}' {
                    out.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            return out;
        }
        // Special control tokens: omit from plain decoded stream
        if (s.starts_with("<|") && s.ends_with("|>"))
            || s == "<s>"
            || s == "</s>"
            || s == "[INST]"
            || s == "[/INST]"
            || s == "<｜begin▁of▁sentence｜>"
            || s == "<｜end▁of▁sentence｜>"
        {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(s.len());
        for ch in s.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
