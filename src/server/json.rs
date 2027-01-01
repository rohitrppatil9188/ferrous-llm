//! Small, bounded JSON reader. Keep number lexemes intact for integer seeds.
use std::collections::BTreeMap;
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Json {
    Null,
    Bool(bool),
    Number(String),
    Str(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}
pub(super) type Result<T> = std::result::Result<T, &'static str>;

impl std::fmt::Display for Json {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Json::Null => f.write_str("null"),
            Json::Bool(v) => write!(f, "{v}"),
            Json::Number(v) => f.write_str(v),
            Json::Str(v) => f.write_str(&quote(v)),
            Json::Array(a) => {
                f.write_str("[")?;
                for (i, v) in a.iter().enumerate() {
                    if i != 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{v}")?;
                }
                f.write_str("]")
            }
            Json::Object(o) => {
                f.write_str("{")?;
                for (i, (k, v)) in o.iter().enumerate() {
                    if i != 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{}:{v}", quote(k))?;
                }
                f.write_str("}")
            }
        }
    }
}

pub(super) fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\x1f' => write!(out, "\\u{:04x}", ch as u32).unwrap(),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

pub(super) fn parse(s: &str) -> Result<Json> {
    let mut p = Parser {
        input: s.as_bytes(),
        remaining: 8192,
    };
    let v = p.value(0)?;
    p.space();
    if !p.input.is_empty() {
        return Err("Trailing JSON data");
    }
    Ok(v)
}
struct Parser<'a> {
    input: &'a [u8],
    remaining: usize,
}
impl Parser<'_> {
    fn take(&mut self, b: u8) -> bool {
        if self.input.first() != Some(&b) {
            return false;
        }
        self.input = &self.input[1..];
        true
    }
    fn need(&mut self, b: u8) -> Result<()> {
        if self.take(b) {
            Ok(())
        } else {
            Err("Invalid JSON punctuation")
        }
    }
    fn space(&mut self) {
        while matches!(self.input.first(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.input = &self.input[1..]
        }
    }
    fn hex(&mut self) -> Result<u32> {
        let mut v = 0;
        for _ in 0..4 {
            let (&b, rest) = self.input.split_first().ok_or("Short Unicode escape")?;
            v = v * 16 + (b as char).to_digit(16).ok_or("Invalid Unicode escape")?;
            self.input = rest;
        }
        Ok(v)
    }
    fn string(&mut self) -> Result<String> {
        self.need(b'"')?;
        let mut out = Vec::new();
        while let Some((&b, rest)) = self.input.split_first() {
            self.input = rest;
            match b {
                b'"' => return String::from_utf8(out).map_err(|_| "Invalid UTF-8"),
                0..=31 => return Err("Unescaped control character"),
                b'\\' => {
                    let (&escape, rest) = rest.split_first().ok_or("Truncated escape")?;
                    self.input = rest;
                    match escape {
                        b'\\' | b'"' | b'/' => out.push(escape),
                        b'r' => out.push(13),
                        b'n' => out.push(10),
                        b't' => out.push(9),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let mut v = self.hex()?;
                            if (0xd800..=0xdbff).contains(&v) {
                                self.need(b'\\')?;
                                self.need(b'u')?;
                                let low = self.hex()?;
                                if !(0xdc00..=0xdfff).contains(&low) {
                                    return Err("Invalid low surrogate");
                                }
                                v = 0x10000 + ((v - 0xd800) << 10) + low - 0xdc00;
                            }
                            let c = char::from_u32(v).ok_or("Invalid code point")?;
                            out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                        }
                        _ => return Err("Invalid JSON escape"),
                    }
                }
                _ => out.push(b),
            }
        }
        Err("Unterminated string")
    }
    fn digits(&mut self) -> Result<()> {
        let n = self.input.iter().take_while(|b| b.is_ascii_digit()).count();
        if n == 0 {
            return Err("Expected digits");
        }
        self.input = &self.input[n..];
        Ok(())
    }
    fn number(&mut self) -> Result<Json> {
        let start = self.input;
        self.take(b'-');
        if !self.take(b'0') {
            self.digits()?
        }
        if self.take(b'.') {
            self.digits()?
        }
        if self.take(b'e') || self.take(b'E') {
            if !self.take(b'+') {
                self.take(b'-');
            }
            self.digits()?;
        }
        let s = std::str::from_utf8(&start[..start.len() - self.input.len()]).unwrap();
        if s.len() > 64 || !s.parse::<f64>().is_ok_and(f64::is_finite) {
            return Err("Number out of range");
        }
        Ok(Json::Number(s.into()))
    }
    fn value(&mut self, depth: usize) -> Result<Json> {
        if depth > 32 || self.remaining == 0 {
            return Err("JSON too complex");
        }
        self.remaining -= 1;
        self.space();
        match self.input.first() {
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b'{') => {
                self.input = &self.input[1..];
                self.space();
                let mut obj = BTreeMap::new();
                if !self.take(b'}') {
                    loop {
                        self.space();
                        let key = self.string()?;
                        self.space();
                        self.need(b':')?;
                        if obj.insert(key, self.value(depth + 1)?).is_some() {
                            return Err("Duplicate JSON field");
                        }
                        self.space();
                        if self.take(b'}') {
                            break;
                        }
                        self.need(b',')?;
                    }
                }
                Ok(Json::Object(obj))
            }
            Some(b'[') => {
                self.input = &self.input[1..];
                self.space();
                let mut a = Vec::new();
                if !self.take(b']') {
                    loop {
                        a.push(self.value(depth + 1)?);
                        self.space();
                        if self.take(b']') {
                            break;
                        }
                        self.need(b',')?;
                    }
                }
                Ok(Json::Array(a))
            }
            _ => {
                for (word, v) in [
                    ("true", Json::Bool(true)),
                    ("false", Json::Bool(false)),
                    ("null", Json::Null),
                ] {
                    if let Some(rest) = self.input.strip_prefix(word.as_bytes()) {
                        self.input = rest;
                        return Ok(v);
                    }
                }
                Err("Expected JSON value")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strings() {
        let s = "\"a\\b\n\0🐦\x1f";
        assert_eq!(parse(&quote(s)), Ok(Json::Str(s.into())));
        assert_eq!(parse(r#""\uD83D\uDC26""#), Ok(Json::Str("🐦".into())));
        assert!(parse(r#"{"n":-0.21E+3,"a":[null,false,true]}"#).is_ok());
    }
    #[test]
    fn reject() {
        for s in [
            "",
            "1 2",
            "01",
            "1e",
            "1.",
            "-.2",
            "1e999",
            "[1,]",
            r#"{"a":2,"a":1}"#,
            r#""\udc00""#,
            r#""\ud800\u1234""#,
            r#""\u0""#,
            "\"\n\"",
            &"[".repeat(200),
        ] {
            assert!(parse(s).is_err(), "{s}")
        }
    }
}
