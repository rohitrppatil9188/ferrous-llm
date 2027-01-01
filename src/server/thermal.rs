//! Opt-in Windows cooling. One bounded, request-scoped sensor stream. Only
//! the inference owner decides whether it is safe to start another step.
#[cfg(any(windows, test))]
use std::io::{BufRead, Read};
use std::{
    sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError},
    time::{Duration, Instant},
};
type Reading = Result<u8, &'static str>;
type Sample = (Instant, Reading);
const PAUSE: u8 = 81;
const RESUME: u8 = 76;
const STOP: u8 = 86;
const MAX_AGE: Duration = Duration::from_millis(1500);
const INVALID: &str = "Invalid GPU temperature sample";

fn hold(temp: u8, paused: bool) -> Result<bool, &'static str> {
    if temp >= STOP {
        return Err("GPU temperature reached safety cutoff");
    }
    Ok(if paused { temp > RESUME } else { temp >= PAUSE })
}

// Each row includes the total count and device index. A short read, missing
// device, duplicate, change of count, or partial line cannot mean "cool".
#[cfg(any(windows, test))]
fn sweep(input: &mut impl BufRead, expected: &mut usize) -> Reading {
    let mut line = String::with_capacity(48);
    let mut max = 0;
    for index in 0..128 {
        line.clear();
        input
            .by_ref()
            .take(64)
            .read_line(&mut line)
            .map_err(|_| INVALID)?;
        if !line.ends_with('\n') {
            return Err(INVALID);
        }
        let mut fields = line.trim().split(',').map(str::trim);
        let count = fields
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or(INVALID)?;
        let gpu = fields
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or(INVALID)?;
        let temp = fields
            .next()
            .and_then(|s| s.parse::<u8>().ok())
            .ok_or(INVALID)?;
        if fields.next().is_some()
            || !(1..=125).contains(&temp)
            || !(1..=128).contains(&count)
            || gpu != index
            || (*expected != 0 && count != *expected)
        {
            return Err(INVALID);
        }
        *expected = count;
        max = max.max(temp);
        if max >= STOP || index + 1 == count {
            return Ok(max);
        }
    }
    Err(INVALID)
}

#[cfg(windows)]
mod sensor {
    use super::*;
    use std::{
        ffi::c_void,
        io::BufReader,
        os::windows::{
            io::{AsRawHandle, FromRawHandle, OwnedHandle},
            process::CommandExt,
        },
        process::{Child, Command, Stdio},
        thread,
    };

    // Layout of JOBOBJECT_EXTENDED_LIMIT_INFORMATION from the Windows SDK.
    // Closing the server's last handle also stops its own child on abrupt exit.
    #[repr(C)]
    #[derive(Default)]
    struct Limits {
        times: [i64; 2],
        flags: u32,
        working_set: [usize; 2],
        active: u32,
        affinity: usize,
        priority: u32,
        scheduling: u32,
        io: [u64; 6],
        memory: [usize; 4],
    }
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(size_of::<Limits>() == 144 && std::mem::offset_of!(Limits, flags) == 16);

    unsafe extern "system" {
        fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            kind: i32,
            info: *const Limits,
            size: u32,
        ) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
    }
    pub(super) struct Monitor {
        child: Child,
        job: Option<OwnedHandle>,
        reader: Option<thread::JoinHandle<()>>,
    }
    impl Drop for Monitor {
        fn drop(&mut self) {
            self.job.take();
            let _ = self.child.kill();
            let _ = self.child.wait();
            if let Some(t) = self.reader.take() {
                let _ = t.join();
            }
        }
    }

    pub(super) fn start(tx: mpsc::SyncSender<Sample>) -> Result<Monitor, &'static str> {
        let mut path = [0u16; 512];
        let len = unsafe { GetSystemDirectoryW(path.as_mut_ptr(), path.len() as u32) } as usize;
        if len == 0 || len >= path.len() {
            return Err("Cannot resolve system directory");
        }
        let dir = std::path::PathBuf::from(
            String::from_utf16(&path[..len]).map_err(|_| "Invalid system path")?,
        );
        let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if job.is_null() {
            return Err("Cannot create temperature monitor job");
        }
        let job = unsafe { OwnedHandle::from_raw_handle(job) };
        let limits = Limits {
            flags: 0x2000,
            ..Limits::default()
        }; // KILL_ON_JOB_CLOSE
        if unsafe {
            SetInformationJobObject(job.as_raw_handle(), 9, &limits, size_of::<Limits>() as u32)
        } == 0
        {
            return Err("Cannot configure temperature monitor job");
        }
        let mut child = Command::new(dir.join("nvidia-smi.exe"))
            .current_dir(&dir)
            .args([
                "--query-gpu=count,index,temperature.gpu",
                "--format=csv,noheader,nounits",
                "--loop-ms=450",
            ])
            .creation_flags(0x08000000)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|_| "Thermal guard requires System32 nvidia-smi.exe")?;
        let pipe = child.stdout.take().expect("requested piped output");
        let mut monitor = Monitor {
            child,
            job: Some(job),
            reader: None,
        };
        if unsafe {
            AssignProcessToJobObject(
                monitor.job.as_ref().unwrap().as_raw_handle(),
                monitor.child.as_raw_handle(),
            )
        } == 0
        {
            return Err("Cannot supervise temperature monitor");
        }
        monitor.reader = Some(
            thread::Builder::new()
                .spawn(move || {
                    let mut input = BufReader::new(pipe);
                    let mut expected = 0;
                    loop {
                        let result = sweep(&mut input, &mut expected);
                        // A full queue terminates the source. Never discard a hot
                        // reading and proceed on the strength of a later cool one.
                        if tx.try_send((Instant::now(), result)).is_err()
                            || result.is_err()
                            || result.is_ok_and(|c| c >= STOP)
                        {
                            break;
                        }
                    }
                })
                .map_err(|_| "Cannot start temperature reader")?,
        );
        Ok(monitor)
    }
}

#[cfg(not(windows))]
mod sensor {
    pub(super) struct Monitor;
    pub(super) fn start(
        _: super::mpsc::SyncSender<super::Sample>,
    ) -> Result<Monitor, &'static str> {
        Err("--thermal-guard requires Windows and the installed NVIDIA monitor")
    }
}

struct Stream {
    rx: Receiver<Sample>,
    last: Option<(Instant, u8)>,
    paused: bool,
}
impl Stream {
    fn accept(&mut self, (at, sample): Sample) -> Result<(), &'static str> {
        let c = sample?;
        self.paused = hold(c, self.paused)?;
        self.last = Some((at, c));
        Ok(())
    }
    fn check(&mut self, cancelled: impl Fn() -> bool) -> Result<(), &'static str> {
        let start = Instant::now();
        let mut waited = false;
        loop {
            loop {
                match self.rx.try_recv() {
                    Ok(reading) => self.accept(reading)?,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return Err("Temperature monitor ended"),
                }
            }
            let (at, temp) = self.last.unwrap_or((start, 0));
            if at.elapsed() >= MAX_AGE {
                return Err("Temperature monitor timed out");
            }
            if temp > 0 && !self.paused {
                if waited {
                    eprintln!(
                        "[thermal] GPU {temp} C, resumed after {:.2}s",
                        start.elapsed().as_secs_f64()
                    );
                }
                return Ok(());
            }
            if cancelled() {
                return Err("Cancelled while cooling");
            }
            if self.paused && !waited {
                waited = true;
                eprintln!("[thermal] GPU {temp} C, pausing");
            }
            if start.elapsed() >= Duration::from_secs(6) {
                return Err("GPU did not cool within the allowed interval");
            }
            match self.rx.recv_timeout(Duration::from_millis(75)) {
                Ok(reading) => self.accept(reading)?,
                Err(RecvTimeoutError::Disconnected) => return Err("Temperature monitor ended"),
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }
}

pub(super) struct Guard {
    live: Option<(Stream, sensor::Monitor)>,
}
impl Guard {
    pub(super) fn new() -> Result<Self, String> {
        let mut guard = Self { live: None };
        guard.check(|| false)?;
        guard.finish();
        eprintln!("[thermal] request monitor, pause {PAUSE}, resume {RESUME}, stop {STOP}");
        Ok(guard)
    }
    pub(super) fn finish(&mut self) {
        self.live = None;
    }
    pub(super) fn check(&mut self, cancelled: impl Fn() -> bool) -> Result<(), &'static str> {
        if self.live.is_none() {
            let (tx, rx) = mpsc::sync_channel(16);
            self.live = Some((
                Stream {
                    rx,
                    last: None,
                    paused: false,
                },
                sensor::start(tx)?,
            ));
        }
        self.live.as_mut().unwrap().0.check(cancelled)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn channel() -> (mpsc::SyncSender<Sample>, Stream) {
        let (tx, rx) = mpsc::sync_channel(8);
        (
            tx,
            Stream {
                rx,
                last: None,
                paused: false,
            },
        )
    }
    #[test]
    fn thermal_probe_rejects_unknown_values_and_selects_hottest() {
        for sample in [
            "",
            "1,0,N/A\n",
            "1,0,-1\n",
            "1,0,0\n",
            "1,0,256\n",
            "1,0,126\n",
            "1,0,55 C\n",
            "1,0,73.5\n",
            "1,0,52",
            "1,0,72,5\n",
            "2,0,51\n2,0,53\n",
            "2,0,57\n",
            "0,0,33\n",
            "2,1,51\n2,0,52\n",
        ] {
            assert!(sweep(&mut sample.as_bytes(), &mut 0).is_err(), "{sample}");
        }
        assert!(sweep(&mut &[0xffu8, b'\n'][..], &mut 0).is_err());
        let mut input = &b"3, 0, 56\r\n3, 1, 82\r\n3, 2, 74\r\n1, 0, 58\r\n"[..];
        let mut count = 0;
        assert_eq!(sweep(&mut input, &mut count), Ok(82));
        assert_eq!(count, 3);
        assert!(sweep(&mut input, &mut count).is_err());
        assert_eq!(sweep(&mut &b"2, 0, 86\n"[..], &mut 0), Ok(86));
    }
    #[test]
    fn pacing_has_hysteresis_and_a_hard_stop() {
        for t in 1..=125 {
            if t >= STOP {
                assert!(hold(t, true).is_err() && hold(t, false).is_err());
            } else {
                assert_eq!(hold(t, false), Ok(t >= 81));
                assert_eq!(hold(t, true), Ok(t > 76));
            }
        }
    }
    #[test]
    fn a_hot_or_failed_async_read_cannot_be_hidden_by_another_sample() {
        for (reading, expected) in [
            (Ok(86), "GPU temperature reached safety cutoff"),
            (Err("unavailable"), "unavailable"),
        ] {
            let (tx, mut s) = channel();
            for sample in [Ok(66), reading, Ok(60)] {
                tx.send((Instant::now(), sample)).unwrap();
            }
            assert_eq!(s.check(|| false), Err(expected));
        }
    }
    #[test]
    fn cancellation_while_hot_never_forwards_a_step() {
        let (tx, mut s) = channel();
        for c in [81, 80, 77] {
            tx.send((Instant::now(), Ok(c))).unwrap();
        }
        assert_eq!(s.check(|| true), Err("Cancelled while cooling"));
        tx.send((Instant::now(), Ok(76))).unwrap();
        s.check(|| false).unwrap();
        assert!(!s.paused);
    }
    #[test]
    fn stale_or_disconnected_sensor_blocks_work() {
        let (tx, mut s) = channel();
        tx.send((Instant::now() - Duration::from_secs(2), Ok(54)))
            .unwrap();
        assert_eq!(s.check(|| false), Err("Temperature monitor timed out"));
        tx.send((Instant::now(), Ok(51))).unwrap();
        s.check(|| false).unwrap();
        drop(tx);
        assert_eq!(s.check(|| false), Err("Temperature monitor ended"));
    }
}
