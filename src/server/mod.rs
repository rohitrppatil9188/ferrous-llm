//! One owning inference thread, limited HTTP readers, one FIFO of ready jobs.
//! No model allocations per client, no CUDA work on the network threads.
#[cfg(test)]
mod agent_tests;
mod api;
mod engine;
mod http;
mod json;
mod output;
mod thermal;
mod tools;
mod verify;
use crate::{CliArgs, CudaContext, GpuKernels};
use json::quote;
use std::collections::VecDeque;
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(crate) struct Config {
    pub host: String,
    pub port: u16,
    pub key: Option<String>,
    pub queue: usize,
    pub batch_prefill: bool,
    pub thermal_guard: bool,
    pub adaptive: bool,
    pub lookahead: bool,
    pub backing: bool,
    pub stable: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            key: None,
            queue: 4,
            batch_prefill: false,
            thermal_guard: false,
            adaptive: false,
            lookahead: false,
            backing: false,
            stable: false,
        }
    }
}
impl Config {
    fn address(&self) -> Result<IpAddr, String> {
        if self.host.eq_ignore_ascii_case("localhost") {
            return Ok(IpAddr::from([127, 0, 0, 1]));
        }
        self.host
            .parse()
            .map_err(|_| "Use a numeric --host address or localhost".into())
    }
    pub(crate) fn validate(&self, c: &CliArgs) -> Result<(), String> {
        if self.key.as_ref().is_some_and(|s| {
            s.is_empty() || !s.bytes().all(|b| b.is_ascii_graphic()) || s.len() > 1024
        }) {
            return Err("Invalid --api-key".into());
        }
        if !self.address()?.is_loopback() && self.key.is_none() {
            return Err("Non-loopback binding requires --api-key. Use a trusted network, HTTP is unencrypted.".into());
        }
        if self.queue > 32 || !(1..=65536).contains(&c.ctx) || c.threads > 128 || c.max_batch > 64 {
            return Err(
                "Use --max-queue 0..32, --ctx-size 1..65536 (model dependent), --threads 0..128, --max-batch 0..64 (model dependent)"
                    .into(),
            );
        }
        if self.stable && (self.lookahead || self.backing) {
            return Err("--stable-experts excludes --backing and --lookahead".into());
        }
        if !self.adaptive && (self.lookahead || self.backing || self.stable) {
            return Err("--backing, --lookahead and --stable-experts require --adaptive".into());
        }
        if !matches!(c.spec.as_str(), "none" | "auto")
            || c.draft_model.is_some()
            || c.cpu_only
            || c.no_bos
        {
            return Err("serve uses one CUDA model with native BOS and --spec none or auto".into());
        }
        Ok(())
    }
}
static STOP: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
fn install_shutdown() -> Result<(), String> {
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: extern "system" fn(u32) -> i32, add: i32) -> i32;
    }
    extern "system" fn signal(code: u32) -> i32 {
        if code <= 1 {
            STOP.store(true, Relaxed);
            1
        } else {
            0
        }
    }
    if unsafe { SetConsoleCtrlHandler(signal, 1) } == 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(())
}
#[cfg(unix)]
fn install_shutdown() -> Result<(), String> {
    unsafe extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    extern "C" fn stop(_: i32) {
        STOP.store(true, Relaxed)
    }
    for sig in [2, 15] {
        if unsafe { signal(sig, stop) } == usize::MAX {
            return Err(std::io::Error::last_os_error().to_string());
        }
    }
    Ok(())
}
fn timestamp() -> Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}
fn ram() -> (usize, usize) {
    let (free, total) = crate::profiler::get_system_ram_bytes();
    ((free >> 20) as usize, (total >> 20) as usize)
}
fn reserve(total: usize) -> usize {
    if total >= 24 * 1024 { 2048 } else { 1536 }
}

struct Job {
    enqueued: std::time::Instant,
    socket: TcpStream,
    request: api::Request,
    id: u64,
}
#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    busy: bool,
    last_id: u64,
}
impl Queue {
    fn depth(&self) -> usize {
        self.jobs.len().saturating_sub(usize::from(!self.busy))
    }
    fn full(&self, limit: usize) -> bool {
        self.jobs.len() + usize::from(self.busy) >= limit + 1
    }
}
struct Shared {
    model: String,
    context: usize,
    key: Option<String>,
    limit: usize,
    queue: Mutex<Queue>,
    ready: Condvar,
    vram: AtomicUsize,
    cancelled: AtomicUsize,
    created: u64,
}
impl Shared {
    fn new(model: String, c: &Config) -> Self {
        Self {
            model,
            context: 0,
            key: c.key.clone(),
            limit: c.queue,
            queue: Mutex::default(),
            ready: Condvar::new(),
            vram: AtomicUsize::new(0),
            cancelled: AtomicUsize::new(0),
            created: timestamp().as_secs(),
        }
    }
    fn healthy(&self) -> bool {
        let (free, total) = ram();
        !STOP.load(Relaxed) && free >= reserve(total) && self.vram.load(Relaxed) >= 220
    }
    fn admit(&self, mut socket: TcpStream, request: api::Request) {
        let mut q = self.queue.lock().unwrap();
        if !self.healthy() {
            drop(q);
            http::error(&mut socket, 503, "Server unavailable or low memory");
            return;
        }
        q.jobs.retain(|j| !http::disconnected(&j.socket));
        if q.full(self.limit) {
            drop(q);
            http::error(&mut socket, 429, "Inference queue full");
            return;
        }
        q.last_id += 1;
        let id = q.last_id;
        q.jobs.push_back(Job {
            enqueued: std::time::Instant::now(),
            socket,
            request,
            id,
        });
        self.ready.notify_one();
    }
    fn next(&self) -> Option<Job> {
        let mut q = self.queue.lock().unwrap();
        if q.jobs.is_empty() && !STOP.load(Relaxed) {
            q = self
                .ready
                .wait_timeout(q, Duration::from_millis(250))
                .unwrap()
                .0;
        }
        if STOP.load(Relaxed) {
            return None;
        }
        let job = q.jobs.pop_front()?;
        q.busy = true;
        Some(job)
    }
    fn route(&self, mut s: TcpStream) {
        if s.set_nonblocking(false).is_err()
            || s.set_write_timeout(Some(Duration::from_secs(3))).is_err()
        {
            return;
        }
        let _ = s.set_nodelay(true);
        let mut head = false;
        let msg = match http::read(&mut s, self.key.as_deref(), &mut head) {
            Ok(m) => m,
            Err((status, why)) => {
                http::reject(&mut s, status, why, head);
                return;
            }
        };
        let path = msg.path.as_str();
        match (msg.method.as_str(), path) {
            ("OPTIONS", _) => {
                let _ = http::send(&mut s, 204, "", true);
            }
            ("GET" | "HEAD", "/health") => {
                let (busy, depth) = {
                    let mut q = self.queue.lock().unwrap();
                    q.jobs.retain(|j| !http::disconnected(&j.socket));
                    (q.busy, q.depth())
                };
                let healthy = self.healthy();
                let state = if healthy { "ok" } else { "unavailable" };
                let extra = if healthy {
                    String::new()
                } else {
                    let error = http::error_body(503, "Server unavailable");
                    format!(",{}", &error[1..error.len() - 1])
                };
                let data = format!(
                    r#"{{"status":"{state}","model":{},"context_length":{},"busy":{busy},"queue_depth":{depth},"max_queue":{},"free_vram_mib":{},"free_ram_mib":{},"cancelled":{}{extra}}}"#,
                    quote(&self.model),
                    self.context,
                    self.limit,
                    self.vram.load(Relaxed),
                    ram().0,
                    self.cancelled.load(Relaxed)
                );
                let _ = http::send(&mut s, if healthy { 200 } else { 503 }, &data, head);
            }
            ("GET" | "HEAD", "/v1/models") => {
                let data = format!(
                    r#"{{"object":"list","data":[{{"id":{},"object":"model","created":{},"owned_by":"local","context_length":{}}}]}}"#,
                    quote(&self.model),
                    self.created,
                    self.context
                );
                let _ = http::send(&mut s, 200, &data, head);
            }
            (
                "POST",
                "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/messages"
                | "/v1/messages/count_tokens",
            ) => {
                use api::Protocol::*;
                let protocol = match path {
                    "/v1/completions" => Text,
                    "/v1/responses" => Responses,
                    "/v1/messages" => Messages,
                    "/v1/messages/count_tokens" => Count,
                    _ => Chat,
                };
                match api::request(&msg.body, protocol, &self.model) {
                    Err((status, msg)) => http::error(&mut s, status, msg),
                    Ok(req) => self.admit(s, req),
                }
            }
            _ => {
                let _ = http::send(
                    &mut s,
                    404,
                    &http::error_body(404, "Unknown endpoint or method"),
                    head,
                );
            }
        }
    }
}

fn listen(listener: TcpListener, shared: Arc<Shared>) {
    let mut readers: Vec<thread::JoinHandle<()>> = Vec::new();
    while !STOP.load(Relaxed) {
        let mut s = match listener.accept() {
            Ok((s, _)) => s,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(4));
                continue;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                eprintln!("[serve] accept: {e}");
                thread::sleep(Duration::from_millis(100));
                continue;
            }
        };
        readers.retain(|h| !h.is_finished());
        if readers.len() >= 12 {
            let _ = s.set_write_timeout(Some(Duration::from_millis(50)));
            http::error(&mut s, 503, "Too many simultaneous HTTP readers");
            continue;
        }
        let state = shared.clone();
        match thread::Builder::new()
            .name("http".into())
            .spawn(move || state.route(s))
        {
            Ok(reader) => readers.push(reader),
            Err(e) => eprintln!("[serve] HTTP reader: {e}"),
        }
    }
    for reader in readers {
        let _ = reader.join();
    }
}
pub(crate) fn run(
    cli: &CliArgs,
    arch: &str,
    cuda: Arc<CudaContext>,
    kernels: Arc<GpuKernels>,
) -> Result<(), String> {
    let cfg = &cli.server;
    let listener = TcpListener::bind((cfg.address()?, cfg.port))
        .map_err(|e| format!("Unable to bind: {e}"))?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let id = std::path::Path::new(&cli.model)
        .file_stem()
        .ok_or("Missing model name")?
        .to_string_lossy()
        .into_owned();
    let mut shared = Shared::new(id, cfg);
    let mut engine = engine::Engine::load(cli, arch, cuda.clone(), kernels)?;
    shared.context = engine.limit;
    let shared = Arc::new(shared);
    if !engine.refresh(&shared) {
        return Err(
            "Not enough memory headroom after loading. Lower cache or context sizes.".into(),
        );
    }
    install_shutdown()?;
    let state = shared.clone();
    let net = thread::Builder::new()
        .name("listener".into())
        .spawn(move || listen(listener, state))
        .map_err(|e| e.to_string())?;
    eprintln!(
        "[serve] http://{addr}/v1 model={} queue={} (Ctrl+C to stop)",
        shared.model, shared.limit
    );
    let mut result = Ok(());
    while !STOP.load(Relaxed) {
        engine.maintain()?;
        engine.refresh(&shared);
        if let Some(job) = shared.next() {
            result = engine.handle(job, &shared);
            shared.queue.lock().unwrap().busy = false;
        }
    }
    let pending = std::mem::take(&mut shared.queue.lock().unwrap().jobs);
    for mut j in pending {
        http::error(&mut j.socket, 503, "Server stopping")
    }
    let _ = net.join();
    let drained = cuda.sync();
    eprintln!("[serve] stopped");
    result.and(drained)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (listener.accept().unwrap().0, peer)
    }

    #[test]
    fn multiple_waiters_keep_admission_order() {
        let shared = Shared::new(
            "test".into(),
            &Config {
                queue: 2,
                ..Config::default()
            },
        );
        let mut peers = Vec::new();
        {
            let mut q = shared.queue.lock().unwrap();
            assert!(!q.full(0));
            for id in 1..=3 {
                let (socket, peer) = pair();
                peers.push(peer);
                let request = api::request(r#"{"prompt":"hello"}"#, false, "test").unwrap();
                q.jobs.push_back(Job {
                    enqueued: std::time::Instant::now(),
                    socket,
                    request,
                    id,
                });
                assert_eq!(q.depth(), (id - 1) as usize);
                assert!(q.full(0));
                assert_eq!(q.full(2), id == 3);
            }
        }
        for id in 1..=3 {
            let job = shared.next().unwrap();
            assert_eq!(job.id, id);
            let mut q = shared.queue.lock().unwrap();
            assert!(q.busy);
            assert_eq!(q.depth(), (3 - id) as usize);
            q.busy = false;
        }
    }

    #[test]
    fn unavailable_before_first_memory_sample() {
        use std::io::{Read, Write};
        let shared = Shared::new("test".into(), &Config::default());
        let (socket, mut peer) = pair();
        peer.write_all(b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 14\r\n\r\n{\"prompt\":\"a\"}").unwrap();
        shared.route(socket);
        let mut result = String::new();
        peer.read_to_string(&mut result).unwrap();
        assert!(result.starts_with("HTTP/1.1 503"));
        let (_, body) = result.split_once("\r\n\r\n").unwrap();
        assert!(json::parse(body).is_ok() && body.contains("\"error\""));
    }
}
