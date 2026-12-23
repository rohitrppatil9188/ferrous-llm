//! Minimal JSON parser and serializer — zero external crates.
//!
//! Supports the subset needed by the `/v1/chat/completions` request/response
//! layer: objects, arrays, strings (with escapes), numbers, booleans, null.
//! Insertion order is preserved in objects (no `HashMap` shuffling).
//! Depth is capped at 64 to prevent stack overflow on adversarial input.

/// A single JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// `f64` value plus the source literal it was parsed from.
    ///
    /// Parsed numbers keep their original text (`1.5e2`, `123456`) so
    /// `to_string(parse(x)) == x` round-trips; numbers constructed in
    /// code have no literal and fall back to `f64` formatting.
    Number { value: f64, literal: Option<String> },
    String(String),
    Array(Vec<Value>),
    /// Insertion-ordered key/value pairs (NOT a `HashMap`).
    Object(Vec<(String, Value)>),
}

impl Value {
    /// Look up a key in an object or an index in an array.
    ///
    /// Numeric keys address arrays; text keys address objects:
    /// `v.get("choices")` then `.get(0)` then `.get("message")`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            Value::Array(items) => {
                let idx: usize = key.parse().ok()?;
                items.get(idx)
            }
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        if let Value::Number { value, .. } = self {
            Some(*value)
        } else {
            None
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let Value::String(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }
}

/// Maximum nesting depth (guards against stack overflow on adversarial input).
const MAX_DEPTH: usize = 64;

/// Parse a JSON document from a byte slice.
///
/// Returns `Err` on any malformed input: truncated values, bad escapes,
/// unknown control characters inside strings, trailing non-whitespace
/// junk, or nesting deeper than `MAX_DEPTH`.
pub fn parse(buf: &[u8]) -> Result<Value, String> {
    let mut p = Parser {
        data: buf,
        pos: 0,
    };
    p.skip_ws()?;
    let v = p.parse_value(0)?;
    p.skip_ws()?;
    if p.pos != p.data.len() {
        return Err("trailing junk after JSON value".into());
    }
    Ok(v)
}

/// Serialize a `Value` to compact JSON (no extra whitespace).
pub fn to_string(v: &Value) -> String {
    let mut s = String::new();
    write_value(&mut s, v);
    s
}

// ── parser internals ─────────────────────────────────────────────────────

struct Parser<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) -> Result<(), String> {
        while self.pos < self.data.len() {
            match self.data[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
        Ok(())
    }

    fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.data.get(self.pos).copied()?;
        self.pos += 1;
        Some(b)
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        match self.bump() {
            Some(b) if b == byte => Ok(()),
            Some(got) => Err(format!("expected {byte:?}, got {got:?}")),
            None => Err("unexpected end of input".into()),
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > MAX_DEPTH {
            return Err("nesting too deep".into());
        }
        let b = self.peek().ok_or("unexpected end of input")?;
        match b {
            b'{' => self.parse_object(depth),
            b'[' => self.parse_array(depth),
            b'"' => Ok(Value::String(self.parse_string()?)),
            b't' => {
                self.parse_lit("true")?;
                Ok(Value::Bool(true))
            }
            b'f' => {
                self.parse_lit("false")?;
                Ok(Value::Bool(false))
            }
            b'n' => {
                self.parse_lit("null")?;
                Ok(Value::Null)
            }
            _ => self.parse_number(),
        }
    }

    fn parse_lit(&mut self, lit: &str) -> Result<(), String> {
        let end = self.pos + lit.len();
        if end > self.data.len() || &self.data[self.pos..end] != lit.as_bytes() {
            return Err(format!("invalid literal at pos {}", self.pos));
        }
        self.pos = end;
        Ok(())
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value, String> {
        self.expect(b'{')?;
        let mut pairs: Vec<(String, Value)> = Vec::new();
        self.skip_ws()?;
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(Value::Object(pairs));
        }
        loop {
            self.skip_ws()?;
            let key = self.parse_string()?;
            self.skip_ws()?;
            self.expect(b':')?;
            self.skip_ws()?;
            let val = self.parse_value(depth + 1)?;
            pairs.push((key, val));
            self.skip_ws()?;
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err("expected ',' or '}' in object".into()),
            }
        }
        Ok(Value::Object(pairs))
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, String> {
        self.expect(b'[')?;
        let mut items: Vec<Value> = Vec::new();
        self.skip_ws()?;
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_ws()?;
            let val = self.parse_value(depth + 1)?;
            items.push(val);
            self.skip_ws()?;
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err("expected ',' or ']' in array".into()),
            }
        }
        Ok(Value::Array(items))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let b = self.bump().ok_or("unterminated string")?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.bump().ok_or("unterminated escape")?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_unicode_escape()?;
                            // Check for a UTF-16 surrogate pair.
                            if (0xD800..0xDC00).contains(&code) {
                                // Expect a low surrogate.
                                if self.data.get(self.pos) == Some(&b'\\')
                                    && self.data.get(self.pos + 1) == Some(&b'u')
                                {
                                    self.pos += 2;
                                    let lo = self.parse_unicode_escape()?;
                                    if !(0xDC00..0xE000).contains(&lo) {
                                        return Err("invalid low surrogate".into());
                                    }
                                    let cp = 0x10000
                                        + ((code - 0xD800) as u32 * 0x400)
                                        + (lo - 0xDC00) as u32;
                                    let ch = char::from_u32(cp)
                                        .ok_or("invalid surrogate pair")?;
                                    out.push(ch);
                                } else {
                                    return Err("unpaired high surrogate".into());
                                }
                            } else {
                                let ch = char::from_u32(code).ok_or("invalid \\u escape")?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(format!("bad escape \\{}", esc as char)),
                    }
                }
                0x00..=0x1F => {
                    return Err("control character in string".into());
                }
                _ => {
                    // Multi-byte UTF-8 sequences: collect the whole char.
                    let len = utf8_len(b).ok_or("invalid UTF-8 byte")?;
                    if len == 1 {
                        out.push(b as char);
                    } else {
                        let mut buf = [b; 4];
                        buf[0] = b;
                        for i in 1..len {
                            buf[i] = self
                                .bump()
                                .ok_or("truncated UTF-8 sequence")?;
                        }
                        let s = std::str::from_utf8(&buf[..len])
                            .map_err(|_| "invalid UTF-8 in string".to_string())?;
                        out.push_str(s);
                    }
                }
            }
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<u32, String> {
        let mut code: u32 = 0;
        for _ in 0..4 {
            let b = self.bump().ok_or("truncated \\u escape")?;
            let h: u32 = match b {
                b'0'..=b'9' => u32::from(b - b'0'),
                b'a'..=b'f' => u32::from(b - b'a') + 10,
                b'A'..=b'F' => u32::from(b - b'A') + 10,
                _ => return Err("non-hex digit in \\u escape".into()),
            };
            code = code * 16 + h;
        }
        Ok(code)
    }

    fn parse_number(&mut self) -> Result<Value, String> {
        let start = self.pos;
        // Optional sign
        if matches!(self.peek(), Some(b'-')) {
            self.pos += 1;
        }
        // Integer part
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid number".into()),
        }
        // Fraction
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("number needs digits after decimal point".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        // Exponent
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("number needs digits in exponent".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.data[start..self.pos])
            .map_err(|_| "invalid number encoding")?;
        let value: f64 = text
            .parse()
            .map_err(|_| format!("invalid number '{text}'"))?;
        Ok(Value::Number {
            value,
            literal: Some(text.to_string()),
        })
    }
}

/// Number of bytes in a UTF-8 sequence starting with `b`.
fn utf8_len(b: u8) -> Option<usize> {
    match b {
        0x00..=0x7F => Some(1),
        0xC0..=0xDF => Some(2),
        0xE0..=0xEF => Some(3),
        0xF0..=0xF7 => Some(4),
        _ => None,
    }
}

// ── serializer internals ─────────────────────────────────────────────────

fn write_value(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number { value, literal } => match literal {
            Some(lit) => out.push_str(lit),
            None => out.push_str(&format_number(*value)),
        }
        Value::String(s) => write_string(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(out, item);
            }
            out.push(']');
        }
        Value::Object(pairs) => {
            out.push('{');
            for (i, (k, val)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(out, k);
                out.push(':');
                write_value(out, val);
            }
            out.push('}');
        }
    }
}

fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Format an `f64` for a constructed (never-parsed) number.
///
/// Finite values use `{}` (shortest round-tripping form for most,
/// including integers printed without a decimal point). Non-finite
/// values have no JSON spelling: emit `null` rather than crashing,
/// keeping the serializer total on adversarial programmatic input.
fn format_number(n: f64) -> String {
    if n.is_finite() {
        n.to_string()
    } else {
        "null".into()
    }
}
