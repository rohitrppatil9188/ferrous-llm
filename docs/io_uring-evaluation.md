# Linux `io_uring` vs. `pread` Thread Pool Evaluation (#7)

This document evaluates adding a zero-crate Linux `io_uring` async `O_DIRECT` backend alongside the existing `pread` thread pool in `src/direct_io_unix.rs`.

## Current Implementation (`src/direct_io_unix.rs`)

- **Mechanism:** Process-wide pool of on-demand worker threads (capped at `MAX_QD`) issuing blocking `FileExt::read_at` (`pread64`) calls on `O_DIRECT` file descriptors.
- **Synchronization:** Single wave in flight per reader, tracked by a `Mutex<WaveState>` + `Condvar`.
- **Fallback:** Automatically falls back to buffered reads when `O_DIRECT` is unsupported (e.g., `tmpfs`), and handles short sector-aligned EOF reads cleanly.
- **External dependencies:** `0` crates (`std` + libc `mmap`/`munmap`).

## Proposed Zero-Crate `io_uring` Design

A zero-crate `io_uring` path would invoke the Linux kernel directly via `syscall(SYS_io_uring_setup, ...)`, `syscall(SYS_io_uring_enter, ...)`, and `mmap()` over the submission queue (SQ), completion queue (CQ), and SQE array—without pulling in `io-uring` or `liburing`.

### Trade-off Comparison

| Dimension | Current `pread` Thread Pool | Raw `io_uring` (`IORING_OP_READ`) |
|---|---|---|
| **Syscalls per wave of `N` experts** | `N` × `pread64` + mutex/condvar wakeups | `1` × `io_uring_enter` to submit + reap |
| **Thread / context-switch overhead** | Up to `MAX_QD` worker threads | `1` caller thread (no worker wakeups) |
| **NVMe Gen3/Gen4/Gen5 latency** | Competitive up to ~`QD=8`; higher tail jitter at `QD=16+` | Lower CPU overhead and tighter p99 latency at high `QD` |
| **Container / seccomp compatibility** | Works everywhere on Linux | Often blocked (`EPERM`/`ENOSYS`) in Docker/WSL/hardened kernels |
| **Unsafe kernel-ABI surface** | Minimal (`mmap`/`munmap` only) | High (versioned `io_uring_params`, memory barriers, ring head/tail atomics) |
| **Maintenance & debuggability** | Simple, easy to audit | Architecture-specific syscall numbers & ring layouts |

## Recommendation

1. **Keep the `pread` thread pool as the default** for `v1.0.x` so Linux release binaries work reliably across bare metal, WSL2, and locked-down containers without carrying unverified unsafe ring ABI code.
2. **Treat `io_uring` as an opt-in backend** (e.g., `--io-uring` or env flag) with mandatory automatic fallback to `pread` on `ENOSYS` / `EPERM` / kernel < `5.6`.
3. **Gate merging an `io_uring` implementation on real hardware A/B numbers** from a Gen4/Gen5 NVMe Linux box comparing `pread` vs `io_uring` on:
   - Cold-start expert streaming throughput (GB/s)
   - Steady-state decode T/s on `Qwen3-30B-A3B-Q6_K`
   - p95/p99 wave completion latency (`direct_io_unix` wave tests)
   - Peak RSS and `MemAvailable` headroom via `scripts/linux_headroom_probe.sh`

## Measurement Checklist (For Linux Contributors)

```bash
# 1. Capture baseline headroom & throughput on current pread pool
./scripts/linux_headroom_probe.sh \
  ./target/release/ferrous-llm bench \
  --model /path/to/Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf \
  --prompt "Explain what a Mixture of Experts neural network is in 3 concise sentences." \
  --max-tokens 64 --ctx 1024 --ram-mb 7000 --runs 3 --chat

# 2. Record kernel + NVMe model + MemAvailable/Swap deltas in Issue #7
uname -a
cat /proc/meminfo | head -n 20
```
