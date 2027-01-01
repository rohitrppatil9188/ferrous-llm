use super::{
    api::{Protocol, Request},
    tools::{Call, Style, Tools},
};
use super::{http, json::quote};
use std::io;
use std::net::TcpStream;

// A tag, a user stop string, and even a UTF-8 code point can span token boundaries.
// Hold back only suffixes that can still become a delimiter.
#[derive(Default)]
struct Filter {
    bytes: Vec<u8>,
    pending: String,
    reason: bool,
    chat: bool,
    stops: Vec<String>,
    matched: Option<String>,
    marker: Option<&'static str>,
    capture: Vec<u8>,
}
impl Filter {
    fn push(
        &mut self,
        bytes: &[u8],
        last: bool,
        mut emit: impl FnMut(bool, &str) -> io::Result<()>,
    ) -> io::Result<bool> {
        if !self.capture.is_empty() {
            self.capture.extend_from_slice(bytes);
            return Ok(false);
        }
        self.bytes.extend_from_slice(bytes);
        while !self.bytes.is_empty() {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    self.pending.push_str(s);
                    self.bytes.clear()
                }
                Err(e) => {
                    let n = e.valid_up_to();
                    self.pending
                        .push_str(std::str::from_utf8(&self.bytes[..n]).unwrap());
                    self.bytes.drain(..n);
                    if let Some(k) = e.error_len() {
                        self.pending.push('\u{fffd}');
                        self.bytes.drain(..k);
                    } else {
                        if last {
                            self.pending.push('\u{fffd}');
                            self.bytes.clear()
                        }
                        break;
                    }
                }
            }
        }
        loop {
            let s = self.pending.as_str();
            let mut cut = s.len();
            let mut action = None;
            let marker = self.marker.filter(|_| !self.reason);
            let tags = if self.chat {
                Some(if self.reason { "</think>" } else { "<think>" })
            } else {
                None
            };
            for (delim, is_stop) in self
                .stops
                .iter()
                .map(|s| (s.as_str(), true))
                .chain(tags.into_iter().chain(marker).map(|s| (s, false)))
            {
                if let Some(i) = s.find(delim) {
                    if i < cut {
                        cut = i;
                        action = Some((delim.len(), is_stop));
                    }
                }
            }
            // A complete stop wins over a longer unfinished delimiter.
            if !last && action.is_none() {
                for delim in self
                    .stops
                    .iter()
                    .map(String::as_str)
                    .chain(tags)
                    .chain(marker)
                {
                    let start = s.len().saturating_sub(delim.len() - 1);
                    for i in start..cut {
                        if s.is_char_boundary(i) && delim.starts_with(&s[i..]) {
                            cut = i;
                            action = None;
                            break;
                        }
                    }
                }
            }
            if cut > 0 {
                emit(self.reason, &s[..cut])?
            }
            self.pending.drain(..cut);
            match action {
                Some((n, true)) => {
                    self.matched = Some(self.pending[..n].to_owned());
                    self.pending.clear();
                    return Ok(true);
                }
                Some((len, false)) => {
                    if marker.is_some_and(|m| self.pending.starts_with(m)) {
                        self.capture.extend_from_slice(self.pending.as_bytes());
                        self.capture.append(&mut self.bytes);
                        self.pending.clear();
                        return Ok(false);
                    }
                    self.pending.drain(..len);
                    self.reason = !self.reason;
                }
                None => return Ok(false),
            }
        }
    }
}

pub(super) struct Reply {
    wire: Wire,
    filter: Filter,
    tools: Tools,
    style: Option<Style>,
}
struct Wire {
    base: String,
    protocol: Protocol,
    stream: bool,
    include_usage: bool,
    content: String,
    reasoning: String,
    uid: String,
    model: String,
    created: u64,
    seq: usize,
}
impl Reply {
    pub fn new(id: u64, model: &str, r: &mut Request, reason: bool, style: Option<Style>) -> Self {
        let chat = r.protocol != Protocol::Text;
        let prefix = if chat { "chatcmpl" } else { "cmpl" };
        let object = if !chat {
            "text_completion"
        } else if r.stream {
            "chat.completion.chunk"
        } else {
            "chat.completion"
        };
        let created = super::timestamp().as_secs();
        let base = format!(
            r#""id":"{prefix}-{created}-{id}","object":"{object}","created":{created},"model":{}"#,
            quote(model)
        );
        let tools = std::mem::take(&mut r.tools);
        let prefix = style.map(|st| tools.prefix(st)).unwrap_or_default();
        Self {
            wire: Wire {
                base,
                protocol: r.protocol,
                stream: r.stream,
                include_usage: r.usage,
                content: String::new(),
                reasoning: String::new(),
                uid: format!("{created}_{id}"),
                model: quote(model),
                created,
                seq: 0,
            },
            filter: Filter {
                reason,
                chat,
                stops: std::mem::take(&mut r.stops),
                marker: style.map(|s| s.markers().0),
                capture: prefix.into_bytes(),
                ..Default::default()
            },
            tools,
            style,
        }
    }
    pub fn start(&mut self, s: &mut TcpStream, prompt: usize) -> io::Result<()> {
        let w = &mut self.wire;
        if w.stream {
            http::stream(s)?;
            match w.protocol {
                Protocol::Chat => chunk(
                    s,
                    &w.base,
                    r#""delta":{"role":"assistant","content":""}"#,
                    "null",
                )?,
                Protocol::Messages => w.message_start(s, prompt)?,
                Protocol::Responses => w.response_start(s)?,
                _ => (),
            }
        }
        Ok(())
    }
    pub fn token(&mut self, s: &mut TcpStream, bytes: &[u8]) -> io::Result<bool> {
        let stop = self
            .filter
            .push(bytes, false, |r, p| self.wire.piece(s, r, p))?;
        Ok(stop
            || self.filter.capture.len() > 128 * 1024
            || self.style == Some(Style::Liquid)
                && self
                    .filter
                    .capture
                    .ends_with(super::tools::LFM_END.as_bytes()))
    }
    pub fn finish(
        &mut self,
        s: &mut TcpStream,
        prompt: usize,
        cached: usize,
        n: usize,
        stopped: bool,
    ) -> io::Result<()> {
        let stop = self
            .filter
            .push(&[], true, |r, p| self.wire.piece(s, r, p))?
            || stopped;
        let w = &mut self.wire;
        if self.filter.capture.len() > 128 * 1024 {
            return fail(
                s,
                w.protocol,
                w.stream,
                400,
                "Tool arguments exceed size limit",
            );
        }
        let calls = if let Some(st) = self
            .style
            .filter(|_| !self.filter.capture.is_empty() || self.tools.required)
        {
            let raw = std::str::from_utf8(&self.filter.capture).map_err(|_| "Invalid tool UTF-8");
            match raw.and_then(|s| self.tools.decode(st, s)) {
                Ok(calls) => calls,
                Err(e) if stop => {
                    eprintln!("[serve] {e}");
                    return fail(
                        s,
                        w.protocol,
                        w.stream,
                        400,
                        "Invalid model tool call. No tool was dispatched.",
                    );
                }
                Err(_) => Vec::new(), // Length cut through a tool. Never dispatch a fragment.
            }
        } else {
            Vec::new()
        };
        let usage = Usage {
            prompt,
            cached,
            n,
            stop,
        };
        match w.protocol {
            Protocol::Responses => w.response_end(s, usage, &calls, &self.tools),
            Protocol::Messages => w.message_end(s, usage, &calls, self.filter.matched.as_deref()),
            _ => w.chat_end(s, usage, &calls),
        }
    }
}
pub(super) fn fail(
    s: &mut TcpStream,
    p: Protocol,
    stream: bool,
    status: u16,
    msg: &str,
) -> io::Result<()> {
    let body = http::error_body(status, msg);
    if !stream {
        return http::send(s, status, &body, false);
    }
    match p {
        Protocol::Responses => named(
            s,
            "error",
            &format!(
                r#"{{"type":"error","code":"server_error","message":{},"param":null}}"#,
                quote(msg)
            ),
        ),
        Protocol::Messages => named(s, "error", &body),
        _ => {
            http::event(s, &body)?;
            http::event(s, "[DONE]")
        }
    }
}
fn named(s: &mut TcpStream, kind: &str, data: &str) -> io::Result<()> {
    use io::Write;
    s.write_all(format!("event: {kind}\ndata: {data}\n\n").as_bytes())
}
#[derive(Clone, Copy)]
struct Usage {
    prompt: usize,
    cached: usize,
    n: usize,
    stop: bool,
}
impl Wire {
    fn piece(&mut self, s: &mut TcpStream, reason: bool, piece: &str) -> io::Result<()> {
        if reason {
            if self.protocol != Protocol::Chat {
                return Ok(());
            }
            self.reasoning.push_str(piece);
        } else {
            if self.stream && self.content.is_empty() {
                match self.protocol {
                    Protocol::Responses => self.open_text(s)?,
                    Protocol::Messages => named(
                        s,
                        "content_block_start",
                        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
                    )?,
                    _ => (),
                }
            }
            self.content.push_str(piece);
        }
        if !self.stream {
            return Ok(());
        }
        let value = quote(piece);
        let key = if reason {
            "reasoning_content"
        } else {
            "content"
        };
        match self.protocol {
            Protocol::Responses => self.ev(
                s,
                "response.output_text.delta",
                &format!(
                    r#""item_id":"msg_{}","output_index":0,"content_index":0,"delta":{value}"#,
                    self.uid
                ),
            ),
            Protocol::Messages => named(
                s,
                "content_block_delta",
                &format!(
                    r#"{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":{value}}}}}"#
                ),
            ),
            Protocol::Chat => chunk(
                s,
                &self.base,
                &format!(r#""delta":{{"{key}":{value}}}"#),
                "null",
            ),
            _ => chunk(
                s,
                &self.base,
                &format!(r#""text":{value},"logprobs":null"#),
                "null",
            ),
        }
    }
    fn chat_end(&self, s: &mut TcpStream, u: Usage, calls: &[Call]) -> io::Result<()> {
        let Usage {
            prompt,
            cached,
            n,
            stop,
        } = u;
        let finish = if !calls.is_empty() {
            r#""tool_calls""#
        } else if stop {
            r#""stop""#
        } else {
            r#""length""#
        };
        let usage = format!(
            r#"{{"prompt_tokens":{prompt},"completion_tokens":{n},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{cached}}}}}"#,
            prompt + n
        );
        let chat = self.protocol == Protocol::Chat;
        let mut records = Vec::new();
        let base = &self.base;
        for (i, c) in calls.iter().enumerate() {
            let index = if self.stream {
                format!(r#""index":{i},"#)
            } else {
                String::new()
            };
            let rec = format!(
                r#"{{{index}"id":"call_{}_{i}","type":"function","function":{{"name":{},"arguments":{}}}}}"#,
                self.uid,
                quote(&c.name),
                quote(&c.json())
            );
            if self.stream {
                chunk(
                    s,
                    base,
                    &format!(r#""delta":{{"tool_calls":[{rec}]}}"#),
                    "null",
                )?;
            } else {
                records.push(rec);
            }
        }
        if self.stream {
            chunk(
                s,
                base,
                if chat {
                    r#""delta":{}"#
                } else {
                    r#""text":"","logprobs":null"#
                },
                finish,
            )?;
            if self.include_usage {
                http::event(s, &format!(r#"{{{base},"choices":[],"usage":{usage}}}"#))?;
            }
            http::event(s, "[DONE]")
        } else {
            let msg = if chat {
                let mut extra = String::new();
                if !records.is_empty() {
                    extra.push_str(&format!(r#","tool_calls":[{}]"#, records.join(",")));
                }
                if !self.reasoning.is_empty() {
                    extra.push_str(&format!(
                        r#","reasoning_content":{}"#,
                        quote(&self.reasoning)
                    ));
                }
                let content = if !calls.is_empty() && self.content.is_empty() {
                    "null".into()
                } else {
                    quote(&self.content)
                };
                format!(r#""message":{{"role":"assistant","content":{content}{extra}}}"#)
            } else {
                format!(r#""text":{},"logprobs":null"#, quote(&self.content))
            };
            http::send(
                s,
                200,
                &format!(
                    r#"{{{base},"choices":[{{"index":0,{msg},"finish_reason":{finish}}}],"usage":{usage}}}"#
                ),
                false,
            )
        }
    }
}
mod messages;
mod responses;
fn chunk(s: &mut TcpStream, base: &str, data: &str, finish: &str) -> io::Result<()> {
    http::event(
        s,
        &format!(r#"{{{base},"choices":[{{"index":0,{data},"finish_reason":{finish}}}]}}"#),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_stop_beats_partial_overlap() {
        for pair in [["b", "abc"], ["abc", "b"]] {
            let mut f = Filter {
                stops: pair.map(String::from).into(),
                ..Default::default()
            };
            let mut out = String::new();
            assert!(
                f.push(b"ab", false, |_, piece| {
                    out.push_str(piece);
                    Ok(())
                })
                .unwrap()
            );
            assert_eq!(out, "a");
        }
    }
    #[test]
    fn every_byte_boundary() {
        let data = "<think>一🐦</think>🌊okαβhidden".as_bytes();
        for size in 1..=data.len() {
            let mut f = Filter {
                chat: true,
                stops: vec!["αβ".into()],
                ..Default::default()
            };
            let mut out = [String::new(), String::new()];
            let mut stopped = false;
            for piece in data.chunks(size) {
                if f.push(piece, false, |r, s| {
                    out[r as usize].push_str(s);
                    Ok(())
                })
                .unwrap()
                {
                    stopped = true;
                    break;
                }
            }
            assert!(stopped);
            assert_eq!(out, ["🌊ok", "一🐦"]);
        }
    }
    #[test]
    fn flush_partial_stop() {
        let mut f = Filter {
            stops: vec!["abc".into(), "bc".into()],
            ..Default::default()
        };
        let mut out = String::new();
        for (data, last) in [("xxab", false), ("", true)] {
            assert!(
                !f.push(data.as_bytes(), last, |_, s| {
                    out.push_str(s);
                    Ok(())
                })
                .unwrap()
            )
        }
        assert_eq!(out, "xxab");
    }
}
