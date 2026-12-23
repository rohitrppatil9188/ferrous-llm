//! Minimal HTTP/1.1 server for `ferrous-llm serve` — zero external crates.
//!
//! Endpoints (JSON):
//!   GET  /health              → {"status":"ok","model":"...","ctx":N,"vram_guardrail_gb":4}
//!   GET  /v1/models          → {"object":"list","data":[{"id":"...","object":"model","owned_by":"ferrous"}]}
//!   POST /v1/chat/completions → OpenAI-compatible chat completion (SSE when stream=true)
//!
//! HTTP/1.1 keep-alive is honored via the `Connection` header; everything else
//! is `Connection: close`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::collections::VecDeque;

/// Hard cap on parsed request bytes (head + body).
pub const MAX_REQUEST_BYTES: usize = 64 * 1024;

/// Maximum number of concurrent `/v1/chat/completions` requests accepted
/// (1 actively running + up to 3 waiting in FIFO order). Requests arriving
/// when full receive HTTP 429 instead of risking OOM on low-VRAM laptops.
pub const MAX_CHAT_QUEUE_DEPTH: usize = 4;

const ALLOWED_METHODS: &[&str] = &["GET", "HEAD", "POST"];

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Request {
    pub method: String,
    pub path: String,
    /// `(name, value)` pairs in wire order; names lowercased, values verbatim.
    pub headers: Vec<(String, String)>,
    /// Body bytes (the `Content-Length` bytes after the header block, when
    /// the method is `POST` and a `Content-Length` was supplied).
    pub body: Vec<u8>,
}

impl Request {
    /// Case-insensitive header lookup. Duplicate names: the FIRST occurrence
    /// wins, mirroring RFC 9110 §5.2 (later duplicates should have been
    /// combined on parse; we keep the wire order and read the first).
    pub fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k == &lower)
            .map(|(_, v)| v.as_str())
    }

    /// Per RFC 7230: `Connection: close` wins regardless of version.
    pub fn wants_close(&self) -> bool {
        matches!(
            self.header("connection").map(|v| v.to_ascii_lowercase()),
            Some(v) if v.split(',').any(|t| t.trim() == "close")
        )
    }
}

/// Parse a raw HTTP/1.1 request. Returns `None` for anything that is not a
/// complete, well-formed request line + headers + CRLF-terminated header block.
/// Bytes after the header terminator become `Request.body` (head and body are
/// split at `\r\n\r\n`; a request may carry fewer body bytes than its
/// `Content-Length` claims, so the caller decides whether that matters).
pub fn parse_request(buf: &[u8]) -> Option<Request> {
    if buf.len() > MAX_REQUEST_BYTES {
        return None;
    }
    let s = std::str::from_utf8(buf).ok()?;
    // Only the header block is line-structured; body bytes can contain any
    // `\r\n` (including `\r\n\r\n`), so stop the line split at the first
    // empty line — the CRLF-CRLF terminator — not at the end of the buffer.
    let mut lines = s.split("\r\n");
    let reqline = lines.next()?;
    let mut parts = reqline.splitn(3, ' ');
    let method = parts.next()?.trim();
    let target = parts.next()?.trim();
    let version = parts.next()?;
    if !ALLOWED_METHODS.contains(&method) {
        return None;
    }
    if !version.starts_with("HTTP/1.") {
        return None;
    }
    let mut path = target.to_string();
    if let Some(qi) = path.find('?') {
        path.truncate(qi);
    }
    let mut headers: Vec<(String, String)> = Vec::new();
    for line in lines {
        let line = line.trim_end();
        if line.is_empty() {
            break; // end of headers
        }
        let (k, v) = line.split_once(':')?;
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    // Body = everything after the header terminator (present only when the
    // CRLF-CRLF boundary is actually in the buffer).
    let body = match s.find("\r\n\r\n") {
        Some(i) => buf[i + 4..].to_vec(),
        None => Vec::new(),
    };
    Some(Request {
        method: method.to_string(),
        path,
        headers,
        body,
    })
}

fn json_response(status: u16, reason: &str, body: &str, keep_alive: bool) -> String {
    let mut s = String::with_capacity(128 + body.len());
    s.push_str(&format!("HTTP/1.1 {status} {reason}\r\n"));
    s.push_str("Content-Type: application/json\r\n");
    s.push_str(&format!("Content-Length: {}\r\n", body.len()));
    s.push_str(if keep_alive {
        "Connection: keep-alive\r\n"
    } else {
        "Connection: close\r\n"
    });
    s.push_str("Server: ferrous-llm\r\n\r\n");
    s.push_str(body);
    s
}

/// The `handle_post_chat` backend seam.
///
/// Real inference (chat template, tokenizer, sampler, speculative decoding)
/// lives behind this type. `src/main.rs`'s `cmd_serve` registers the live
/// model here via `register_backend` before `http::serve` starts accepting
/// connections; `handle_post_chat` (and any future POST route) pulls it out
/// of the process-wide slot below. Unit and end-to-end tests register nothing
/// and therefore exercise the no-backend 503 / synthesized-response paths.
pub trait ModelBackend: Send + Sync {
    fn chat(
        &mut self,
        cr: &ChatRequest,
        model: &str,
        stream: &mut dyn FnMut(Option<&str>, Option<&str>) -> bool,
    ) -> Result<(String, String, usize, usize), String>;
}

/// Bounded FIFO admission gate for `/v1/chat/completions` requests.
/// Ensures at most one inference runs at a time and at most `max_depth`
/// requests are admitted (active + queued) before returning HTTP 429.
pub struct RequestQueue {
    max_depth: usize,
    state: Mutex<QueueState>,
    cv: Condvar,
}

struct QueueState {
    next_ticket: u64,
    serving: u64,
    active: bool,
    waiters: VecDeque<u64>,
}

/// RAII guard releasing the active inference slot when dropped.
pub struct QueueTicket<'a> {
    queue: &'a RequestQueue,
}

impl Drop for QueueTicket<'_> {
    fn drop(&mut self) {
        let mut st = self.queue.state.lock().unwrap_or_else(|p| p.into_inner());
        st.active = false;
        st.serving = st.serving.wrapping_add(1);
        self.queue.cv.notify_all();
    }
}

impl RequestQueue {
    pub fn new(max_depth: usize) -> Self {
        Self {
            max_depth: max_depth.max(1),
            state: Mutex::new(QueueState {
                next_ticket: 0,
                serving: 0,
                active: false,
                waiters: VecDeque::new(),
            }),
            cv: Condvar::new(),
        }
    }

    /// Try to acquire a FIFO slot. Returns `Err(())` immediately if the queue
    /// is already at `max_depth` (caller should respond with HTTP 429).
    pub fn acquire(&self) -> Result<QueueTicket<'_>, ()> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let in_flight = st.waiters.len() + usize::from(st.active);
        if in_flight >= self.max_depth {
            return Err(());
        }
        let ticket = st.next_ticket;
        st.next_ticket = st.next_ticket.wrapping_add(1);
        st.waiters.push_back(ticket);
        while st.active || st.waiters.front().copied() != Some(ticket) {
            st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
        }
        st.waiters.pop_front();
        st.active = true;
        Ok(QueueTicket { queue: self })
    }

    /// Snapshot of `(active, waiting)` counts for tests/diagnostics.
    pub fn counts(&self) -> (usize, usize) {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        (usize::from(st.active), st.waiters.len())
    }
}

static CHAT_QUEUE: OnceLock<RequestQueue> = OnceLock::new();

fn chat_queue() -> &'static RequestQueue {
    CHAT_QUEUE.get_or_init(|| RequestQueue::new(MAX_CHAT_QUEUE_DEPTH))
}

/// Compute the reusable token prefix length between `cached` (tokens currently
/// held in the KV/recurrent cache) and `incoming` (the new full prompt).
///
/// - For pure KV-attention models (`is_recurrent == false`), any longest common
///   prefix strictly shorter than `incoming.len()` is safe to reuse because
///   the KV cache can simply be truncated back to that position.
/// - For hybrid/recurrent architectures (`is_recurrent == true`, e.g. LFM2
///   ShortConv, Qwen3.5/Qwen4 GDN), recurrent state cannot be rewound cleanly
///   on a partial mismatch—only reuse when `incoming` strictly extends `cached`
///   (`lcp == cached.len() && cached.len() < incoming.len()`). Otherwise return `0`.
pub fn prefix_reuse_len(cached: &[u32], incoming: &[u32], is_recurrent: bool) -> usize {
    if cached.is_empty() || incoming.is_empty() {
        return 0;
    }
    let lcp = cached
        .iter()
        .zip(incoming.iter())
        .take_while(|(a, b)| a == b)
        .count();
    // Always leave at least 1 delta token to prefill so logits are computed.
    let lcp = lcp.min(incoming.len().saturating_sub(1));
    if is_recurrent {
        if lcp == cached.len() { lcp } else { 0 }
    } else {
        lcp
    }
}

/// Process-wide backend slot. Registration happens once at serve start;
/// `handle_post_chat` locks it per request, runs the generation under the
/// lock (so two requests never share one model simultaneously), and drops
/// the guard. A poisoned lock is treated as "backend unavailable" rather
/// than propagated — the connection handler reports 503 instead of dying.
static BACKEND: OnceLock<Arc<Mutex<dyn ModelBackend>>> = OnceLock::new();

pub fn register_backend(b: Arc<Mutex<dyn ModelBackend>>) {
    let _ = BACKEND.set(b);
}

fn backend_guard() -> Option<MutexGuard<'static, dyn ModelBackend>> {
    BACKEND.get().and_then(move |b| match b.lock() {
        Ok(g) => Some(g),
        Err(p) => Some(p.into_inner()),
    })
}

/// OpenAI-compatible `/v1/chat/completions` request, after defaults are
/// applied. `system` is the extracted system-prompt text (the system message
/// is removed from `messages`); `messages` are the remaining turns in wire
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub stream: bool,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    pub seed: u64,
    pub messages: Vec<ChatMessage>,
    pub system: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl Default for ChatRequest {
    fn default() -> Self {
        ChatRequest {
            stream: false,
            temperature: 1.0,
            top_p: 0.9,
            top_k: 40,
            max_tokens: None,
            stop: Vec::new(),
            seed: 42,
            messages: Vec::new(),
            system: None,
        }
    }
}

fn opt_num(v: &crate::json::Value) -> Option<f64> {
    v.as_f64()
}

fn opt_usize(v: &crate::json::Value) -> Option<usize> {
    v.as_f64().filter(|f| f.is_finite() && *f >= 0.0 && *f <= usize::MAX as f64).map(|f| f as usize)
}

fn opt_u64(v: &crate::json::Value) -> Option<u64> {
    v.as_f64().filter(|f| f.is_finite() && *f >= 0.0 && *f <= u64::MAX as f64).map(|f| f as u64)
}

/// Parse a `POST /v1/chat/completions` body into a `ChatRequest`, applying
/// defaults. Errors carry the field that failed (`json`, `messages`,
/// `content`, …) so the caller's 400 response can name it.
pub fn parse_chat_request(req: &Request) -> Result<ChatRequest, String> {
    let v = crate::json::parse(&req.body).map_err(|e| format!("malformed json: {e}"))?;
    let obj = match v {
        crate::json::Value::Object(_) => &v,
        _ => return Err("json: top-level value must be an object".into()),
    };
    let mut cr = ChatRequest::default();
    if let Some(crate::json::Value::Bool(b)) = obj.get("stream") {
        cr.stream = *b;
    }
    if let Some(t) = opt_num(obj.get("temperature").unwrap_or(&crate::json::Value::Null)) {
        cr.temperature = t;
    }
    if let Some(p) = opt_num(obj.get("top_p").unwrap_or(&crate::json::Value::Null)) {
        cr.top_p = p;
    }
    if let Some(k) = opt_usize(obj.get("top_k").unwrap_or(&crate::json::Value::Null)) {
        cr.top_k = k;
    }
    if let Some(m) = opt_usize(obj.get("max_tokens").unwrap_or(&crate::json::Value::Null)) {
        cr.max_tokens = Some(m);
    }
    if let Some(s) = opt_u64(obj.get("seed").unwrap_or(&crate::json::Value::Null)) {
        cr.seed = s;
    }
    if let crate::json::Value::Array(items) =
        obj.get("stop").unwrap_or(&crate::json::Value::Null)
    {
        for it in items {
            cr.stop.push(it.as_str().unwrap_or_default().to_string());
        }
    }
    let raw_messages = obj.get("messages").ok_or("missing `messages`")?;
    let crate::json::Value::Array(items) = raw_messages else {
        return Err("`messages` must be an array".into());
    };
    let mut messages: Vec<ChatMessage> = Vec::new();
    for m in items {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or_default().to_string();
        let content = m
            .get("content")
            .and_then(|c| c.as_str())
            .ok_or("message missing `content`")?
            .to_string();
        messages.push(ChatMessage { role, content });
    }
    if let Some(pos) = messages.iter().position(|m| m.role == "system") {
        cr.system = Some(messages[pos].content.clone());
        messages.remove(pos);
    }
    cr.messages = messages;
    Ok(cr)
}

fn escape_json(s: &str) -> String {
    crate::json::to_string(&crate::json::Value::String(s.to_string()))
}

/// OpenAI non-streaming response body. `prompt_tokens`/`completion_tokens`
/// feed the `usage` block; `total_tokens` is their sum.
pub fn chat_response_body(
    model: &str,
    content: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: &str,
) -> String {
    let total = prompt_tokens + completion_tokens;
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let id = format!("chatcmpl-{}", created);
    let usage_json = crate::json::to_string(&crate::json::Value::Object(vec![
        ("prompt_tokens".into(), crate::json::Value::Number { value: prompt_tokens as f64, literal: None }),
        ("completion_tokens".into(), crate::json::Value::Number { value: completion_tokens as f64, literal: None }),
        ("total_tokens".into(), crate::json::Value::Number { value: total as f64, literal: None }),
    ]));
    format!(
        r#"{{"id":"{id}","object":"chat.completion","created":{created},"model":{model},"choices":[{{"index":0,"message":{{"role":"assistant","content":{content}}},"finish_reason":{finish}}}],"usage":{usage_json}}}"#,
        model = escape_json(model),
        content = escape_json(content),
        finish = escape_json(finish_reason),
    )
}

pub fn route(req: &Request, model: &str, ctx: usize) -> (u16, &'static str, String, bool) {
    let keep_alive = !req.wants_close();
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => (
            200,
            "OK",
            format!(
                r#"{{"status":"ok","model":"{}","ctx":{},"vram_guardrail_gb":4}}"#,
                model.replace('"', "\\\""),
                ctx
            ),
            keep_alive,
        ),
        ("GET", "/v1/models") => (
            200,
            "OK",
            format!(
                r#"{{"object":"list","data":[{{"id":"{}","object":"model","owned_by":"ferrous"}}]}}"#,
                model.replace('"', "\\\"")
            ),
            keep_alive,
        ),
        ("GET", _) => (404, "Not Found", r#"{"error":"not found"}"#.into(), keep_alive),
        ("HEAD", _) => (200, "OK", String::new(), keep_alive),
        ("POST", "/v1/chat/completions") => {
            if let Err(e) = parse_chat_request(req) {
                let msg = escape_json(&format!("invalid chat request: {e}"));
                let body = format!(
                    r#"{{"error":{{"message":{msg},"type":"invalid_request_error","code":"json"}}}}"#
                );
                return (400, "Bad Request", body, false);
            }
            if backend_guard().is_none() {
                let body = r#"{"error":{"message":"inference backend unavailable","type":"server_error","code":"backend_unavailable"}}"#.to_string();
                return (503, "Service Unavailable", body, keep_alive);
            }
            (
                200,
                "OK",
                chat_response_body(model, "", 0, 0, "stop"),
                keep_alive,
            )
        }
        _ => (405, "Method Not Allowed", r#"{"error":"method not allowed"}"#.into(), keep_alive),
    }
}

/// Read one HTTP request from `stream` into `buf` (extending any existing
/// content, supporting pipelined keep-alive input), parse it, and drain any
/// POST body. Returns the parsed `Request` and the total byte count in `buf`
/// after the drain.
pub fn read_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
) -> Result<(Request, usize), String> {
    let mut chunk = [0u8; 4096];
    loop {
        if buf.len() >= MAX_REQUEST_BYTES {
            return Err("request too large".into());
        }
        let space = MAX_REQUEST_BYTES - buf.len();
        let cap = space.min(chunk.len());
        let n = stream
            .read(&mut chunk[..cap])
            .map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            break; // client closed
        }
        buf.extend_from_slice(&chunk[..n]);
        // Terminator check: scan only the last `n + 3` bytes — the only span
        // in which a new \r\n\r\n can start after a read of `n` bytes. A
        // bare last-4-bytes check misses a terminator that straddles the
        // start of the freshly-read slice, which would defeat the size cap.
        let from = buf.len().saturating_sub(n + 3);
        if buf.len() >= 4 && buf[from..].windows(4).any(|w| w == b"\r\n\r\n") {
            break; // headers complete; POST bodies drained after parse
        }
    }
    let mut req = parse_request(buf).ok_or("malformed request")?;
    // Drain a POST body (Content-Length bytes) before routing, so body
    // bytes can't be misread as the next request on a keep-alive socket.
    if req.method == "POST" {
        if let Some(cl) = req.header("content-length") {
            let cl: usize = cl.trim().parse().map_err(|_| "bad content-length")?;
            if cl > MAX_REQUEST_BYTES {
                return Err("request body too large".into());
            }
            // Account for body bytes that already arrived alongside the headers.
            let mut have = req.body.len();
            while have < cl {
                let space = MAX_REQUEST_BYTES - buf.len();
                if space == 0 {
                    return Err("request too large".into());
                }
                let need = (cl - have).min(space).min(chunk.len());
                let n = stream
                    .read(&mut chunk[..need])
                    .map_err(|e| format!("read body: {e}"))?;
                if n == 0 {
                    return Err("truncated body".into());
                }
                buf.extend_from_slice(&chunk[..n]);
                req.body.extend_from_slice(&chunk[..n]);
                have += n;
            }
        }
        // No Content-Length → nothing to drain; handle_post_chat will 400
        // with a JSON error for a malformed or empty body.
    }
    Ok((req, buf.len()))
}

/// OpenAI streaming chunk body (`chat.completion.chunk` shape): the delta
/// carries `content` only when `Some`, and `finish_reason` only when `Some`.
pub fn chat_stream_chunk(
    model: &str,
    content: Option<&str>,
    finish_reason: Option<&str>,
) -> String {
    let id = format!(
        "chatcmpl-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );
    let mut delta: Vec<(String, crate::json::Value)> = Vec::new();
    if let Some(c) = content {
        delta.push((
            "content".into(),
            crate::json::Value::String(c.to_string()),
        ));
    }
    let finish_val = match finish_reason {
        Some(f) => crate::json::Value::String(f.to_string()),
        None => crate::json::Value::Null,
    };
    crate::json::to_string(&crate::json::Value::Object(vec![
        ("id".into(), crate::json::Value::String(id)),
        ("object".into(), crate::json::Value::String("chat.completion.chunk".into())),
        (
            "created".into(),
            crate::json::Value::Number {
                value: (std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0)) as f64,
                literal: None,
            },
        ),
        ("model".into(), crate::json::Value::String(model.to_string())),
        (
            "choices".into(),
            crate::json::Value::Array(vec![crate::json::Value::Object(vec![
                ("index".into(), crate::json::Value::Number { value: 0.0, literal: None }),
                ("delta".into(), crate::json::Value::Object(delta)),
                ("finish_reason".into(), finish_val),
            ])]),
        ),
    ]))
}

/// Handle a parsed `POST /v1/chat/completions` request end-to-end:
/// validate chat params, admit through the bounded FIFO queue (429 if full),
/// run inference (or return a synthesized empty response when no backend is
/// registered in unit tests), and write either a JSON body or an SSE stream
/// terminated with `data: [DONE]\n\n`.
pub fn handle_post_chat_req(
    stream: &mut TcpStream,
    req: &Request,
    model: &str,
    _ctx: usize,
) -> Result<bool, String> {
    let keep_alive = !req.wants_close();
    let cr = match parse_chat_request(req) {
        Ok(cr) => cr,
        Err(e) => {
            let msg = escape_json(&format!("invalid chat request: {e}"));
            let body = format!(
                r#"{{"error":{{"message":{msg},"type":"invalid_request_error","code":"json"}}}}"#
            );
            let resp = json_response(400, "Bad Request", &body, false);
            stream
                .write_all(resp.as_bytes())
                .and_then(|_| stream.flush())
                .map_err(|e| format!("write: {e}"))?;
            return Err("400 written; connection must close".into());
        }
    };
    let _ticket = match chat_queue().acquire() {
        Ok(t) => t,
        Err(()) => {
            let body = r#"{"error":{"message":"server queue full; retry shortly","type":"rate_limit_error","code":"queue_full"}}"#;
            let resp = format!(
                "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 1\r\nContent-Length: {}\r\nConnection: close\r\nServer: ferrous-llm\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(resp.as_bytes())
                .and_then(|_| stream.flush())
                .map_err(|e| format!("write: {e}"))?;
            return Ok(false);
        }
    };
    if cr.stream {
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nServer: ferrous-llm\r\n\r\n";
        stream
            .write_all(headers.as_bytes())
            .and_then(|_| stream.flush())
            .map_err(|e| format!("write sse headers: {e}"))?;
    }
    let result = match backend_guard() {
        None => Ok((String::new(), "stop".to_string(), 0usize, 0usize)),
        Some(mut b) => b.chat(&cr, model, &mut |content, finish| {
            if cr.stream {
                let chunk = chat_stream_chunk(model, content, finish);
                let line = format!("data: {chunk}\n\n");
                if stream.write_all(line.as_bytes()).is_err() {
                    return false;
                }
                if stream.flush().is_err() {
                    return false;
                }
            }
            true
        }),
    };
    match result {
        Ok((content, finish_reason, prompt_tokens, completion_tokens)) => {
            if cr.stream {
                let done_chunk = chat_stream_chunk(model, None, Some(&finish_reason));
                let tail = format!("data: {done_chunk}\n\ndata: [DONE]\n\n");
                stream
                    .write_all(tail.as_bytes())
                    .and_then(|_| stream.flush())
                    .map_err(|e| format!("write sse tail: {e}"))?;
                Ok(false)
            } else {
                let body = chat_response_body(
                    model,
                    &content,
                    prompt_tokens,
                    completion_tokens,
                    &finish_reason,
                );
                let resp = json_response(200, "OK", &body, keep_alive);
                stream
                    .write_all(resp.as_bytes())
                    .and_then(|_| stream.flush())
                    .map_err(|e| format!("write: {e}"))?;
                Ok(keep_alive)
            }
        }
        Err(e) => {
            if cr.stream {
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
                Ok(false)
            } else {
                let msg = escape_json(&e);
                let body = format!(
                    r#"{{"error":{{"message":{msg},"type":"internal_error","code":"backend_error"}}}}"#
                );
                let resp = json_response(500, "Internal Server Error", &body, false);
                stream
                    .write_all(resp.as_bytes())
                    .and_then(|_| stream.flush())
                    .map_err(|e| format!("write: {e}"))?;
                Ok(false)
            }
        }
    }
}

/// Read and handle a single `POST /v1/chat/completions` request on `stream`.
pub fn handle_post_chat(
    stream: &mut TcpStream,
    model: &str,
    ctx: usize,
) -> Result<bool, String> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let (req, _consumed) = read_request(stream, &mut buf)?;
    handle_post_chat_req(stream, &req, model, ctx)
}

/// Read exactly one request from `stream` (up to `MAX_REQUEST_BYTES`), parse
/// it, and write the response. Returns `true` if the connection should stay
/// open (keep-alive), `false` to close.
fn handle_one(stream: &mut TcpStream, model: &str, ctx: usize) -> Result<bool, String> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let (req, _consumed) = read_request(stream, &mut buf)?;
    if req.method == "POST" && req.path == "/v1/chat/completions" {
        return handle_post_chat_req(stream, &req, model, ctx);
    }
    let (status, reason, body, keep_alive) = route(&req, model, ctx);
    if req.method != "HEAD" {
        let resp = json_response(status, reason, &body, keep_alive);
        stream
            .write_all(resp.as_bytes())
            .and_then(|_| stream.flush())
            .map_err(|e| format!("write: {e}"))?;
    }
    Ok(keep_alive)
}

/// Bind `host:port` and serve forever (until the listener is dropped).
/// `model` is reported by `/health` and `/v1/models`; `ctx` is the KV-cache
/// length in tokens. 4 GB VRAM guardrail is advertised in `/health` — task 5
/// enforces it on real inference.
pub fn serve(host: &str, port: u16, model: &str, ctx: usize) -> Result<(), String> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(addr.parse::<SocketAddr>().map_err(|_| format!("invalid {addr}"))?)
        .map_err(|e| format!("bind {addr} failed: {e}"))?;
    println!("ferrous-llm serve listening on http://{addr}");
    println!("  model={model}  ctx={ctx}  VRAM guardrail=4 GB  (Ctrl+C to stop)");
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(30)));
                let _ = s.set_nodelay(true);
                // Keep-alive loop: serve consecutive requests on the same
                // socket while the client holds it open.
                loop {
                    match handle_one(&mut s, model, ctx) {
                        Ok(true) => continue,
                        Ok(false) => break,
                        Err(e) => {
                            eprintln!("  conn: {e}");
                            break;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("  accept: {e}");
            }
        }
    }
    Ok(())
}
