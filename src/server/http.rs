//! Exactly one request per connection. Bounded headers, body, time and readers.
use super::json::quote;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const MAX_HEADER: usize = 16 * 1024;
const MAX_BODY: usize = 1024 * 1024;
const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, HEAD, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta, OpenAI-Organization, OpenAI-Project, X-Requested-With\r\nAccess-Control-Expose-Headers: Retry-After\r\n";
pub(super) struct Message {
    pub method: String,
    pub path: String,
    pub body: String,
}
type Bad = (u16, &'static str);
const MALFORMED: Bad = (400, "Malformed HTTP request");
const TIMEOUT: Bad = (400, "Incomplete or timed out request");
const TOO_BIG: Bad = (400, "Request exceeds size limit");

fn token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"!#$%&'*+-.^_|~".contains(&c) || c == 96)
}
fn local(authority: &str) -> bool {
    let host = authority
        .rsplit_once(':')
        .filter(|(_, p)| p.parse::<u16>().is_ok())
        .map_or(authority, |(h, _)| h);
    host.eq_ignore_ascii_case("localhost")
        || host
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}
struct Head {
    method: String,
    path: String,
    len: usize,
}
fn head(raw: &str, key: Option<&str>) -> Result<Head, Bad> {
    let mut lines = raw.split("\r\n");
    let mut line = lines.next().ok_or(MALFORMED)?.split(' ');
    let method = line.next().ok_or(MALFORMED)?;
    let uri = line.next().ok_or(MALFORMED)?;
    if !token(method)
        || !uri.starts_with('/')
        || !uri.bytes().all(|b| b.is_ascii_graphic())
        || line.next() != Some("HTTP/1.1")
        || line.next().is_some()
    {
        return Err(MALFORMED);
    }
    let mut length = None;
    let mut auth = None;
    let mut api_key = None;
    let mut host = None;
    let mut origin = None;
    for (i, l) in lines.enumerate() {
        let (name, v) = l.split_once(':').ok_or(MALFORMED)?;
        if i >= 100 || !token(name) || v.bytes().any(|b| b != 9 && (b < 32 || b == 127)) {
            return Err(MALFORMED);
        }
        let v = v.trim_matches([' ', '\t']);
        match name.to_ascii_lowercase().as_str() {
            "host" => {
                if host.replace(v).is_some() || v.is_empty() {
                    return Err(MALFORMED);
                }
            }
            "origin" => {
                if origin.replace(v).is_some() {
                    return Err(MALFORMED);
                }
            }
            "content-length" => {
                if length.is_some() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(MALFORMED);
                }
                length = Some(v.parse::<usize>().map_err(|_| MALFORMED)?);
            }
            "transfer-encoding" | "expect" => {
                return Err((400, "Use a fixed Content-Length without Expect"));
            }
            "x-api-key" => {
                if api_key.replace(v).is_some() {
                    return Err(MALFORMED);
                }
            }
            "authorization" => {
                if auth.replace(v).is_some() {
                    return Err(MALFORMED);
                }
            }
            _ => {}
        }
    }
    let host = host.ok_or(MALFORMED)?;
    if key.is_none()
        && (!local(host)
            || origin.is_some_and(|v| {
                !v.split_once("://")
                    .is_some_and(|(scheme, h)| matches!(scheme, "http" | "https") && local(h))
            }))
    {
        return Err((403, "Use a local origin or configure a server API key"));
    }
    if let Some(expected) = key.filter(|_| method != "OPTIONS") {
        let valid = match (auth, api_key) {
            (Some(a), None) => a.split_once(' ').is_some_and(|(kind, value)| {
                kind.eq_ignore_ascii_case("Bearer") && value == expected
            }),
            (None, Some(k)) => k == expected,
            _ => false,
        };
        if !valid {
            return Err((401, "Invalid or missing API key"));
        }
    }
    if method == "POST" && length.is_none() {
        return Err((400, "Content-Length required"));
    }
    let len = length.unwrap_or(0);
    if len > MAX_BODY {
        return Err(TOO_BIG);
    }
    if method != "POST" && len != 0 {
        return Err(MALFORMED);
    }
    Ok(Head {
        method: method.into(),
        path: uri.split('?').next().unwrap().into(),
        len,
    })
}
pub(super) fn read(
    s: &mut TcpStream,
    key: Option<&str>,
    is_head: &mut bool,
) -> Result<Message, Bad> {
    let deadline = Instant::now() + Duration::from_secs(8);
    let mut buf = Vec::new();
    let mut chunk = [0; 8192];
    let mut more = |buf: &mut Vec<u8>| -> Result<(), Bad> {
        let left = deadline
            .checked_duration_since(Instant::now())
            .ok_or(TIMEOUT)?;
        s.set_read_timeout(Some(left)).map_err(|_| TIMEOUT)?;
        let n = s.read(&mut chunk).map_err(|_| TIMEOUT)?;
        if n == 0 {
            return Err(TIMEOUT);
        }
        buf.extend_from_slice(&chunk[..n]);
        Ok(())
    };
    let end = loop {
        let start = buf.len().saturating_sub(3);
        more(&mut buf)?;
        *is_head = buf.starts_with(b"HEAD ");
        if let Some(i) = buf[start..].windows(4).position(|w| w == b"\r\n\r\n") {
            break i + start;
        }
        if buf.len() > MAX_HEADER {
            return Err(TOO_BIG);
        }
    };
    if end > MAX_HEADER {
        return Err(TOO_BIG);
    }
    let h = head(
        std::str::from_utf8(&buf[..end]).map_err(|_| MALFORMED)?,
        key,
    )?;
    let total = end + 4 + h.len;
    while buf.len() < total {
        more(&mut buf)?
    }
    if buf.len() != total {
        return Err(MALFORMED);
    }
    let body = String::from_utf8(buf.split_off(end + 4)).map_err(|_| (400, "Expected UTF-8"))?;
    Ok(Message {
        method: h.method,
        path: h.path,
        body,
    })
}
pub(super) fn send(s: &mut TcpStream, status: u16, body: &str, head_only: bool) -> io::Result<()> {
    let phrase = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        429 => "Too Many Requests",
        _ => "Service Unavailable",
    };
    let extra = match status {
        429 | 503 => "Retry-After: 1\r\n",
        401 => "WWW-Authenticate: Bearer\r\n",
        _ => "",
    };
    let len = if status == 204 {
        String::new()
    } else {
        format!("Content-Length: {}\r\n", body.len())
    };
    let header = format!(
        "HTTP/1.1 {status} {phrase}\r\n{CORS}{extra}Content-Type: application/json\r\n{len}Connection: close\r\n\r\n"
    );
    s.write_all(header.as_bytes())?;
    if !head_only {
        s.write_all(body.as_bytes())?
    }
    Ok(())
}
pub(super) fn error_body(status: u16, msg: &str) -> String {
    let (kind, code) = match status {
        401 => ("authentication_error", "invalid_api_key"),
        429 => ("rate_limit_error", "queue_full"),
        503 => ("server_error", "unavailable"),
        404 => ("invalid_request_error", "not_found"),
        _ => ("invalid_request_error", "invalid_request"),
    };
    format!(
        r#"{{"type":"error","error":{{"message":{},"type":"{kind}","param":null,"code":"{code}"}}}}"#,
        quote(msg)
    )
}
pub(super) fn error(s: &mut TcpStream, status: u16, msg: &str) {
    let _ = send(s, status, &error_body(status, msg), false);
}
// A client may send headers and body in different writes. Windows can reset
// the connection (discarding our 401) if we close with unread POST data.
// Send the rejection immediately, then drain briefly without parsing the body.
pub(super) fn reject(s: &mut TcpStream, status: u16, msg: &str, head: bool) {
    if send(s, status, &error_body(status, msg), head).is_err()
        || s.shutdown(std::net::Shutdown::Write).is_err()
    {
        return;
    }
    let deadline = Instant::now() + Duration::from_millis(250);
    let mut buf = [0u8; 8192];
    let mut left = MAX_BODY;
    while left > 0 {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() || s.set_read_timeout(Some(remaining)).is_err() {
            break;
        }
        match s.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => left = left.saturating_sub(n),
        }
    }
}
pub(super) fn stream(s: &mut TcpStream) -> io::Result<()> {
    s.write_all(format!("HTTP/1.1 200 OK\r\n{CORS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n").as_bytes())
}
pub(super) fn event(s: &mut TcpStream, data: &str) -> io::Result<()> {
    s.write_all(format!("data: {data}\n\n").as_bytes())
}
pub(super) fn disconnected(s: &TcpStream) -> bool {
    if s.set_nonblocking(true).is_err() {
        return true;
    }
    let result = s.peek(&mut [0]);
    if s.set_nonblocking(false).is_err() {
        return true;
    }
    // No pipelining. A FIN or a reset cancels at the next model boundary.
    !matches!(result,Err(e) if matches!(e.kind(),io::ErrorKind::WouldBlock|io::ErrorKind::Interrupted))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_framing() {
        let h = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n";
        for v in [
            "",
            "Content-Length: 1\r\ncontent-length: 1",
            "Transfer-Encoding: chunked",
            "Content-Length: +1",
            "Content-Length: 99999999999",
            "Host: a\r\nContent-Length: 1",
            " x: v\r\nContent-Length: 0",
        ] {
            assert!(head(&format!("{h}{v}"), None).is_err(), "{v}")
        }
        assert!(head(&format!("{h}Content-Length: 20"), None).is_ok());
    }
    #[test]
    fn bearer_and_browser() {
        let h = "GET /health HTTP/1.1\r\nHost: [::1]:8080";
        assert!(head(h, Some("key")).is_err());
        assert!(head(&format!("{h}\r\nauthorization: bearer key"), Some("key")).is_ok());
        assert!(head(&format!("{h}\r\nOrigin: https://example.org"), None).is_err());
        assert!(head(&format!("{h}\r\nOrigin: http://127.0.0.1:3000"), None).is_ok());
        assert!(head(&h.replace("GET", "OPTIONS"), Some("key")).is_ok());
    }
}
