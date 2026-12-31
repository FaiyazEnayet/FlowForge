use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::error::{EvalError, EvalResult};

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> EvalResult<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(m) => Ok(m),
            _ => Err(EvalError::ParseError("expected JSON object".to_string())),
        }
    }

    pub fn as_array(&self) -> EvalResult<&Vec<JsonValue>> {
        match self {
            JsonValue::Array(a) => Ok(a),
            _ => Err(EvalError::ParseError("expected JSON array".to_string())),
        }
    }

    pub fn as_f64(&self) -> EvalResult<f64> {
        match self {
            JsonValue::Number(n) => Ok(*n),
            _ => Err(EvalError::ParseError("expected JSON number".to_string())),
        }
    }

    pub fn as_f64_vec(&self) -> EvalResult<Vec<f64>> {
        self.as_array()?.iter().map(|v| v.as_f64()).collect()
    }

    pub fn as_f64_mat(&self) -> EvalResult<Vec<Vec<f64>>> {
        self.as_array()?.iter().map(|v| v.as_f64_vec()).collect()
    }

    pub fn as_f64_tensor3(&self) -> EvalResult<Vec<Vec<Vec<f64>>>> {
        self.as_array()?.iter().map(|v| v.as_f64_mat()).collect()
    }

    pub fn as_i64(&self) -> EvalResult<i64> {
        match self {
            JsonValue::Number(n) if n.is_finite() => Ok(*n as i64),
            _ => Err(EvalError::ParseError("expected JSON integer".to_string())),
        }
    }

    pub fn as_usize(&self) -> EvalResult<usize> {
        let v = self.as_i64()?;
        if v < 0 {
            return Err(EvalError::ParseError(format!(
                "expected non-negative integer, got {v}"
            )));
        }
        Ok(v as usize)
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(n) => {
                if n.is_finite() {
                    let _ = write!(out, "{n:?}");
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::String(s) => write_escaped_string(s, out),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

pub fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn fmt_f64_or_null(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.15e}")
    } else {
        "null".to_string()
    }
}

pub fn parse_json(input: &str) -> EvalResult<JsonValue> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(EvalError::ParseError(format!(
            "trailing characters at byte {}",
            parser.pos
        )));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn expect(&mut self, expected: u8) -> EvalResult<()> {
        match self.next() {
            Some(b) if b == expected => Ok(()),
            _ => Err(EvalError::ParseError(format!(
                "expected '{}' at byte {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_value(&mut self) -> EvalResult<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            _ => Err(EvalError::ParseError(format!(
                "unexpected token at byte {}",
                self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> EvalResult<JsonValue> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(EvalError::ParseError(format!(
                "invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self) -> EvalResult<JsonValue> {
        self.expect(b'{')?;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => {
                    return Err(EvalError::ParseError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self) -> EvalResult<JsonValue> {
        self.expect(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => {
                    return Err(EvalError::ParseError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_string(&mut self) -> EvalResult<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Ok(out),
                b'\\' => match self.next() {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'b') => out.push('\x08'),
                    Some(b'f') => out.push('\x0c'),
                    Some(b'n') => out.push('\n'),
                    Some(b'r') => out.push('\r'),
                    Some(b't') => out.push('\t'),
                    Some(b'u') => {
                        let code = self.parse_hex4()?;
                        let ch = char::from_u32(code).ok_or_else(|| {
                            EvalError::ParseError(format!("invalid unicode escape \\u{code:04x}"))
                        })?;
                        out.push(ch);
                    }
                    _ => return Err(EvalError::ParseError("invalid escape sequence".to_string())),
                },
                c if c.is_ascii() => out.push(c as char),
                c => {
                    let start = self.pos - 1;
                    let width = if c & 0xE0 == 0xC0 {
                        2
                    } else if c & 0xF0 == 0xE0 {
                        3
                    } else {
                        4
                    };
                    let end = start + width;
                    if end > self.bytes.len() {
                        return Err(EvalError::ParseError(
                            "truncated UTF-8 sequence".to_string(),
                        ));
                    }
                    let s = std::str::from_utf8(&self.bytes[start..end]).map_err(|_| {
                        EvalError::ParseError("invalid UTF-8 in string".to_string())
                    })?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
        Err(EvalError::ParseError("unterminated string".to_string()))
    }

    fn parse_hex4(&mut self) -> EvalResult<u32> {
        if self.pos + 4 > self.bytes.len() {
            return Err(EvalError::ParseError(
                "truncated unicode escape".to_string(),
            ));
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| EvalError::ParseError("invalid unicode escape".to_string()))?;
        self.pos += 4;
        u32::from_str_radix(s, 16)
            .map_err(|_| EvalError::ParseError("invalid hex in unicode escape".to_string()))
    }

    fn parse_number(&mut self) -> EvalResult<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| EvalError::ParseError("invalid number bytes".to_string()))?;
        let val: f64 = s
            .parse()
            .map_err(|_| EvalError::ParseError(format!("invalid number '{s}'")))?;
        Ok(JsonValue::Number(val))
    }
}
