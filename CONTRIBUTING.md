# Contributing to FerrousLLM

Thank you for your interest in contributing to **FerrousLLM**! Whether you want to submit a GPU benchmark report, add a new model architecture, optimize a CUDA/AVX kernel, or help port the engine to Linux, contributions are welcome.

---

## Core Design Rules

Before opening a Pull Request, please keep these core project principles in mind:

1. **Zero External Cargo Crates:** `Cargo.toml` intentionally has **0** third-party crate dependencies (`std` + OS/CUDA driver FFI only). Please do not add external Rust crates.
2. **Verify Math Against FP32 Reference:** Any new quantization format, CUDA kernel, SIMD kernel, or attention/MoE op must include a unit test validating numerical accuracy against an FP32 reference implementation.
3. **Never Compromise Memory Safety Headroom:** FerrousLLM is built to run safely on constrained consumer laptops (4 GB VRAM + 16 GB RAM). Changes must never cause runaway OS swap thrashing or OOM crashes — always enforce safe VRAM/RAM reserves.
4. **Honest Benchmarks Only:** Never fake, extrapolate, or cherry-pick numbers. Include cold-start/TTFT, steady-state decode T/s, peak VRAM/RAM, and hardware specs.

---

## High-Impact Areas Looking for Contributions

- **New Model Architectures:** Gemma 4 (`gemma4`), `qwen35moe`, Vision/Multimodal (`mmproj` CLIP/SigLIP/Qwen-VL).
- **Kernel Optimizations:** 2-row / warp-register LUT fast paths for dense I-quants (`IQ4_XS`, `IQ3_XXS`, `IQ2_XXS`), Linux `io_uring` async path.
- **Cross-Platform Expansion:** Vulkan Compute / AMD & Intel GPU support, macOS / Apple Silicon Metal, CPU-only fallback without NVIDIA driver.
- **Hardware Benchmarks:** Real-world `bench` reports on RTX 20xx, 30xx, 40xx, and 50xx GPUs (Windows & Linux) using our [Hardware Benchmark Issue Template](.github/ISSUE_TEMPLATE/hardware_benchmark.md) or [Discussions #15](https://github.com/rohitrppatil9188/ferrous-llm/discussions/15).

---

## Local Development Setup (Windows x64 & Linux x86-64)

### Prerequisites
- [Rust](https://rustup.rs/) (`rustc >= 1.85`, edition 2024)
- **Windows:** Visual Studio C++ Build Tools (MSVC) + [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (`nvcc` in `CUDA_PATH` or `PATH`)
- **Linux:** Standard C/C++ toolchain + NVIDIA CUDA Toolkit (`nvcc` auto-discovered via `CUDA_PATH`, `/opt/cuda`, `/usr/local/cuda`, or `PATH`)

### Build & Run Tests

```bash
# Build optimized release binary (universal sm_75 PTX by default)
cargo build --release

# Optional: compile specifically for your local GPU architecture
# FERROUS_CUDA_ARCH=sm_86 cargo build --release   # RTX 30xx
# FERROUS_CUDA_ARCH=sm_89 cargo build --release   # RTX 40xx
# FERROUS_CUDA_ARCH=sm_120 cargo build --release  # RTX 50xx

# Run the full suite on an NVIDIA machine
cargo test --release --locked --offline -- --test-threads=1
```

---

### Linux CI on GitHub

[Linux CI](https://github.com/rohitrppatil9188/ferrous-llm/actions/workflows/linux.yml) runs on pull requests targeting `main`, pushes to `main` and `release/**`, and **Run workflow** in Actions. The [job](.github/workflows/linux.yml) installs the CUDA compiler, checks the zero-crate policy, builds with warnings treated as errors, checks all four PTX modules and runs selected CPU tests, including Linux direct I/O. Add new CPU test groups to the selection when needed.

Use an NVIDIA machine for the full suite. For server changes, include the model, context limit and flags used for [client checks](docs/coding-clients.md#reproduce-the-checks). Keep API keys, private prompts and local paths out of reports.

## Pull Request Checklist

1. Ensure `cargo build --release` succeeds with **0 warnings and 0 errors**.
2. Ensure `cargo test --release --locked --offline -- --test-threads=1` passes **100% of unit tests**.
3. If modifying inference performance or memory scheduling, include **Before vs. After** live `bench` output on at least one real GGUF model.
4. Keep commits focused, clean, and free of large model files or temporary logs.
