use std::env;
#[cfg(windows)]
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    fn SetDllDirectoryA(lpPathName: *const c_char) -> c_int;
}

/// Compile `.cu` -> `.ptx` directly via NVIDIA's official NVRTC DLL (zero MSVC STL header dependency!).
/// Used when `.toolchain/cuda12/bin/nvrtc64_120_0.dll` is present to emit universally compatible
/// CUDA 12.0 PTX `.version 8.0` (works on 2023+ GeForce 528 through 2026 RTX 50-series drivers!).
#[cfg(windows)]
fn compile_with_nvrtc(
    nvrtc_dir: &Path,
    nvrtc_dll: &Path,
    kernels_dir: &Path,
    out_dir: &Path,
    cuda_arch: &str,
) -> bool {
    type NvrtcProgram = *mut c_void;
    type FnCreate = unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int;
    type FnCompile = unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int;
    type FnGetSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int;
    type FnGetBuf = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int;
    type FnDestroy = unsafe extern "C" fn(*mut NvrtcProgram) -> c_int;

    unsafe {
        let dir_c = CString::new(nvrtc_dir.to_string_lossy().as_ref()).unwrap();
        let _ = SetDllDirectoryA(dir_c.as_ptr());
        let dll_c = CString::new(nvrtc_dll.to_string_lossy().as_ref()).unwrap();
        let lib = LoadLibraryA(dll_c.as_ptr());
        if lib.is_null() {
            return false;
        }
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let p = GetProcAddress(lib, concat!($name, "\0").as_ptr() as *const c_char);
                if p.is_null() {
                    return false;
                }
                std::mem::transmute::<*mut c_void, $ty>(p)
            }};
        }
        let create: FnCreate = sym!("nvrtcCreateProgram", FnCreate);
        let compile: FnCompile = sym!("nvrtcCompileProgram", FnCompile);
        let get_log_size: FnGetSize = sym!("nvrtcGetProgramLogSize", FnGetSize);
        let get_log: FnGetBuf = sym!("nvrtcGetProgramLog", FnGetBuf);
        let get_ptx_size: FnGetSize = sym!("nvrtcGetPTXSize", FnGetSize);
        let get_ptx: FnGetBuf = sym!("nvrtcGetPTX", FnGetBuf);
        let destroy: FnDestroy = sym!("nvrtcDestroyProgram", FnDestroy);

        let common_src = std::fs::read_to_string(kernels_dir.join("common.cuh"))
            .expect("read kernels/common.cuh");
        let iq_src = std::fs::read_to_string(kernels_dir.join("iq_tables.cuh"))
            .expect("read kernels/iq_tables.cuh");
        let common_c = CString::new(common_src).unwrap();
        let iq_c = CString::new(iq_src).unwrap();
        let common_name = CString::new("common.cuh").unwrap();
        let iq_name = CString::new("iq_tables.cuh").unwrap();
        let headers = [common_c.as_ptr(), iq_c.as_ptr()];
        let inc_names = [common_name.as_ptr(), iq_name.as_ptr()];

        let virt_arch = if let Some(rest) = cuda_arch.strip_prefix("sm_") {
            format!("compute_{rest}")
        } else {
            cuda_arch.to_string()
        };
        let opt_arch = CString::new(format!("--gpu-architecture={virt_arch}")).unwrap();
        let opt_fast = CString::new("--use_fast_math").unwrap();
        let opts = [opt_arch.as_ptr(), opt_fast.as_ptr()];

        for cu_name in &["quant_gemv.cu", "ops.cu", "attention.cu", "qwen4.cu"] {
            let src_path = kernels_dir.join(cu_name);
            if !src_path.exists() {
                continue;
            }
            let src = std::fs::read_to_string(&src_path).expect("read .cu file");
            let src_c = CString::new(src).unwrap();
            let name_c = CString::new(*cu_name).unwrap();

            let mut prog: NvrtcProgram = std::ptr::null_mut();
            let rc = create(&mut prog, src_c.as_ptr(), name_c.as_ptr(), headers.len() as c_int, headers.as_ptr(), inc_names.as_ptr());
            assert_eq!(rc, 0, "nvrtcCreateProgram({cu_name}) failed with rc={rc}");

            let crc = compile(prog, opts.len() as c_int, opts.as_ptr());
            if crc != 0 {
                let mut log_sz = 0usize;
                let _ = get_log_size(prog, &mut log_sz);
                let mut log_buf = vec![0u8; log_sz.max(1)];
                let _ = get_log(prog, log_buf.as_mut_ptr() as *mut c_char);
                let log_str = CStr::from_ptr(log_buf.as_ptr() as *const c_char).to_string_lossy();
                let _ = destroy(&mut prog);
                panic!("nvrtc failed compiling {cu_name} (rc={crc}):\n{log_str}");
            }

            let mut ptx_sz = 0usize;
            let rc_sz = get_ptx_size(prog, &mut ptx_sz);
            assert_eq!(rc_sz, 0, "nvrtcGetPTXSize({cu_name}) failed: {rc_sz}");
            let mut ptx_buf = vec![0u8; ptx_sz];
            let rc_ptx = get_ptx(prog, ptx_buf.as_mut_ptr() as *mut c_char);
            assert_eq!(rc_ptx, 0, "nvrtcGetPTX({cu_name}) failed: {rc_ptx}");
            let _ = destroy(&mut prog);

            // Strip trailing NUL byte (NVRTC includes it; gpu_ops.rs appends its own NUL cleanly)
            if ptx_buf.last() == Some(&0) {
                ptx_buf.pop();
            }
            let stem = cu_name.trim_end_matches(".cu");
            let ptx_out = out_dir.join(format!("{stem}.ptx"));
            std::fs::write(&ptx_out, &ptx_buf).expect("write .ptx");
        }
        true
    }
}

/// The local NVRTC toolchain is a Windows DLL; other hosts always go through nvcc.
#[cfg(not(windows))]
fn compile_with_nvrtc(_: &Path, _: &Path, _: &Path, _: &Path, _: &str) -> bool {
    false
}

const NVCC: &str = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
const LIST_SEP: &str = if cfg!(windows) { ";" } else { ":" };

/// Cheap probe: returns Ok(()) if we can *spawn* `exe`, Err if the OS says the
/// binary is not found. Used only on the no-CUDA-root path to decide whether to
/// fall back to the `ferrous_no_cuda` build instead of letting the real `.status()`
/// call panic. We use `.spawn()` (not `.status()`) so the probe binary is killed
/// immediately and cannot race the real invocation that follows it.
fn spawn_probe(exe: &Path) -> Result<(), std::io::Error> {
    let mut cmd = Command::new(exe);
    cmd.arg("--version");
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::null());
    cmd.stderr(std::process::Stdio::null());
    let mut child = cmd.spawn()?;
    let _ = child.kill();
    let _ = child.wait();
    Ok(())
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(ferrous_no_cuda)");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels_dir = manifest_dir.join("kernels");

    println!("cargo:rerun-if-changed=kernels/common.cuh");
    println!("cargo:rerun-if-changed=kernels/iq_tables.cuh");
    println!("cargo:rerun-if-changed=kernels/quant_gemv.cu");
    println!("cargo:rerun-if-changed=kernels/ops.cu");
    println!("cargo:rerun-if-changed=kernels/attention.cu");
    println!("cargo:rerun-if-changed=kernels/qwen4.cu");
    println!("cargo:rerun-if-changed=build.rs");

    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=FERROUS_CUDA_ARCH");

    // Target sm_75 PTX by default so the single binary runs across GTX 16xx, RTX 20xx, 30xx, 40xx & 50xx!
    let cuda_arch = env::var("FERROUS_CUDA_ARCH").unwrap_or_else(|_| "sm_75".to_string());

    // Fast, MSVC-independent path: if local .toolchain/cuda12/bin/nvrtc64_120_0.dll exists (and no CUDA_PATH override),
    // compile via official NVIDIA CUDA 12.0 NVRTC -> PTX 8.0 (runs on 2023+ GeForce 528 through 2026 RTX 50-series!).
    let explicit_cuda_path = env::var("CUDA_PATH").ok().filter(|s| !s.trim().is_empty());
    let local_nvrtc_dir = manifest_dir.join(".toolchain").join("cuda12").join("bin");
    let local_nvrtc_dll = local_nvrtc_dir.join("nvrtc64_120_0.dll");
    if explicit_cuda_path.is_none() && local_nvrtc_dll.exists() {
        if compile_with_nvrtc(&local_nvrtc_dir, &local_nvrtc_dll, &kernels_dir, &out_dir, &cuda_arch) {
            return;
        }
    }

    // Standard nvcc path: CUDA_PATH env var, local .toolchain/cuda13, standard Windows CUDA install, or PATH nvcc
    let local_cuda13 = manifest_dir.join(".toolchain").join("cuda13");
    let cuda_root: Option<PathBuf> = if let Some(cp) = explicit_cuda_path {
        let p = PathBuf::from(cp);
        if p.join("bin").join(NVCC).exists() { Some(p) } else { None }
    } else if local_cuda13.join("bin").join(NVCC).exists() {
        Some(local_cuda13)
    } else if cfg!(not(windows)) {
        ["/opt/cuda", "/usr/local/cuda"]
            .iter()
            .map(PathBuf::from)
            .find(|p| p.join("bin").join(NVCC).exists())
    } else {
        let std_root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        std_root.exists().then(|| {
            let mut vers: Vec<PathBuf> = std::fs::read_dir(std_root)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.join("bin").join(NVCC).exists())
                .collect();
            vers.sort();
            vers.pop()
        }).flatten()
    };
    // No CUDA root found via any ladder step. Try bare `nvcc` on PATH; if even that is
    // missing, fall back to the no-CUDA build (empty PTX blobs, CPU-only unit tests)
    // instead of hard-panicking. This makes CI on a plain ubuntu/windows runner (no
    // GPU toolchain) succeed and run the zero-dep assertion + CPU-only tests.
    let has_root = cuda_root.is_some();
    let nvcc = cuda_root
        .as_ref()
        .map(|r| r.join("bin").join(NVCC))
        .unwrap_or_else(|| PathBuf::from("nvcc"));

    // Probe whether bare `nvcc` is actually invocable. When we have no CUDA root, we
    // must NOT let `.status()` panic on a missing binary — that would break no-CUDA CI.
    let bare_nvcc_missing = !has_root && spawn_probe(&nvcc).is_err();
    if bare_nvcc_missing {
        println!("cargo:rustc-cfg=ferrous_no_cuda");
        eprintln!(
            "ferrous-llm build: no CUDA toolchain found (no NVRTC DLL, no CUDA_PATH, no .toolchain/cuda13, no system CUDA, bare `nvcc` not on PATH). \
             Building with ferrous_no_cuda fallback — PTX kernels will be empty, run CPU-only tests."
        );
        return;
    }

    // Locate MSVC host compiler & Windows SDK headers for nvcc
    let mut path_entries: Vec<PathBuf> = Vec::new();
    let mut include_entries: Vec<PathBuf> = Vec::new();

    if let Some(ref root) = cuda_root {
        path_entries.push(root.join("bin"));
        path_entries.push(root.join("nvvm").join("bin"));
        include_entries.push(root.join("include"));
        include_entries.push(root.join("include").join("cccl"));
    }

    // Auto-discover latest MSVC under VS BuildTools / Community / Professional / Enterprise
    for vs_root in &[
        r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\18\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC",
    ] {
        let p = Path::new(vs_root);
        if p.exists() {
            if let Ok(entries) = std::fs::read_dir(p) {
                let mut vers: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
                vers.sort();
                if let Some(latest) = vers.last() {
                    path_entries.push(latest.join("bin").join("Hostx64").join("x64"));
                    include_entries.push(latest.join("include"));
                    break;
                }
            }
        }
    }

    let sdk_inc_root = Path::new(r"C:\Program Files (x86)\Windows Kits\10\Include");
    if sdk_inc_root.exists() {
        if let Ok(entries) = std::fs::read_dir(sdk_inc_root) {
            let mut vers: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
            vers.sort();
            if let Some(latest) = vers.last() {
                include_entries.push(latest.join("ucrt"));
                include_entries.push(latest.join("shared"));
                include_entries.push(latest.join("um"));
            }
        }
    }

    let old_path = env::var("PATH").unwrap_or_default();
    let new_path = path_entries
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .chain(std::iter::once(old_path))
        .collect::<Vec<_>>()
        .join(LIST_SEP);

    let old_inc = env::var("INCLUDE").unwrap_or_default();
    let new_inc = include_entries
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .chain(std::iter::once(old_inc))
        .collect::<Vec<_>>()
        .join(LIST_SEP);

    let arch_flag = format!("-arch={cuda_arch}");

    for cu_name in &["quant_gemv.cu", "ops.cu", "attention.cu", "qwen4.cu"] {
        let src = kernels_dir.join(cu_name);
        if !src.exists() {
            continue;
        }
        let stem = cu_name.trim_end_matches(".cu");
        let ptx_out = out_dir.join(format!("{stem}.ptx"));
        let status = Command::new(&nvcc)
            .env("PATH", &new_path)
            .env("INCLUDE", &new_inc)
            .arg("-ptx")
            .arg("-allow-unsupported-compiler")
            .arg(&arch_flag)
            .arg("-O3")
            .arg("--use_fast_math")
            .arg("-I")
            .arg(&kernels_dir)
            .arg(&src)
            .arg("-o")
            .arg(&ptx_out)
            .status()
            .unwrap_or_else(|e| panic!("Failed to invoke nvcc ({nvcc:?}): {e}"));
        if !status.success() {
            panic!("nvcc failed compiling {cu_name} with status {status}");
        }
    }
}
