//! Minimal HTTP/1.1 server for `ferrous-llm serve` — zero external crates.
//!
//! Endpoints (GET only, JSON):
//!   GET /health      → {"status":"ok","model":"...","ctx":N,"vram_guardrail_gb":4}
//!   GET /v1/models   → {"object":"list","data":[{"id":"...","object":"model","owned_by":"ferrous"}]}
//!
//! HTTP/1.1 keep-alive is honored via the `Connection` header; everything else
//! is `Connection: close`. Request bodies are rejected with 405/400 (POST is
//! the one method allowed to carry a body; task 5 adds /v1/chat/completions).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};

/// Hard cap on parsed request bytes (head + body). Serve-side guardrail;
/// task 5 (chat completions) raises its own limit for prompt bodies.
pub const MAX_REQUEST_BYTES: usize = 64 * 1024;

const ALLOWED_METHODS: &[&str] = &["GET", "HEAD", "POST"];

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Request {
    pub method: String,
    pub path: String,
    /// Header names lowercased; values verbatim.
    pub headers: HashMap<String, String>,
}

impl Request {
    /// Case-insensitive header lookup.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(|s| s.as_str())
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
pub fn parse_request(buf: &[u8]) -> Option<Request> {
    if buf.len() > MAX_REQUEST_BYTES {
        return None;
    }
    let s = std::str::from_utf8(buf).ok()?;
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
    let mut headers = HashMap::new();
    for line in lines {
        let line = line.trim_end();
        if line.is_empty() {
            break; // end of headers
        }
        let (k, v) = line.split_once(':')?;
        headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
    }
    Some(Request {
        method: method.to_string(),
        path,
        headers,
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

/// Route a parsed request. `body: &str` is the model identifier (for
/// `/v1/models` and `/health` reporting); `ctx` is the KV-cache length in
/// tokens. Returns `(status, reason, body, keep_alive)`.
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
    let req = parse_request(buf).ok_or("malformed request")?;
    // Drain a POST body (Content-Length bytes) before routing, so body
    // bytes can't be misread as the next request on a keep-alive socket.
    if req.method == "POST" {
        if let Some(cl) = req.header("content-length") {
            let cl: usize = cl.trim().parse().map_err(|_| "bad content-length")?;
            if cl > MAX_REQUEST_BYTES {
                return Err("request body too large".into());
            }
            let mut have = 0usize;
            while have < cl {
                let space = MAX_REQUEST_BYTES - buf.len();
                if space == 0 {
                    return Err("request too large".into());
                }
                // `space` can exceed `chunk.len()` (e.g. a 64 KB body with
                // an 8 KB head leaves 56 KB of space but only 4 KB of chunk);
                // cap the read to what the buffer can actually hold.
                let cap = space.min(chunk.len());
                let n = stream
                    .read(&mut chunk[..cap])
                    .map_err(|e| format!("read body: {e}"))?;
                if n == 0 {
                    return Err("truncated body".into());
                }
                buf.extend_from_slice(&chunk[..n]);
                have += n;
            }
        }
        // No Content-Length → nothing to drain; route() will 405 POST anyway.
    }
    Ok((req, buf.len()))
}

/// Read exactly one request from `stream` (up to `MAX_REQUEST_BYTES`), parse
/// it, and write the response. Returns `true` if the connection should stay
/// open (keep-alive), `false` to close.
fn handle_one(stream: &mut TcpStream, model: &str, ctx: usize) -> Result<bool, String> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let (req, consumed) = read_request(stream, &mut buf)?;
    let (status, reason, body, keep_alive) = route(&req, model, ctx);
    if req.method != "HEAD" {
        let resp = json_response(status, reason, &body, keep_alive);
        stream
            .write_all(resp.as_bytes())
            .and_then(|_| stream.flush())
            .map_err(|e| format!("write: {e}"))?;
    }
    // Consume all parsed bytes so the next keep-alive request starts clean.
    let _ = consumed;
    buf.truncate(0);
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
