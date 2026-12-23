# Linux RAM & Swap Headroom Profile

Ferrous ships prebuilt Linux x64 binaries with `sm_75` PTX embedded — no CUDA
Toolkit is required to *run* them. This document describes how the 3-tier
per-expert memory engine sizes its **Tier 1 (RAM) expert cache** on Linux,
and how `MemAvailable` (not total RAM or swap) drives the budget.

All numbers below are the actual formulas in `src/model.rs` (auto-sizing) and
`src/profiler.rs` (`get_system_ram_bytes()`), not estimates.

## What the engine measures on Linux

`get_system_ram_bytes()` on `#[cfg(unix)]` reads `/proc/meminfo`:

| Value | Source | Fallback |
|---|---|---|
| `total_ram` | `MemTotal:` | 16 GiB |
| `avail_ram` | `MemAvailable:` (falls back to `MemFree:`) | `total / 2` |
| `/proc` unreadable | — | `(4 GiB avail, 16 GiB total)` |

Key detail: **`avail_ram` is `MemAvailable`**, which the kernel computes as
free RAM plus reclaimable page cache, **excluding swap**. Swap is therefore
indirect — a system under reclaim pressure shows a lower `MemAvailable` and the
engine automatically takes a smaller Tier 1 budget. That is the "zero OOM,
zero swap thrashing" guarantee from the README, and it is why the budget
scales with how much memory the OS actually has free at launch, not with the
label on the RAM stick.

## The auto-sizing formula

With no `--ram-mb` flag set, `src/model.rs` computes:

```text
os_reserve  = 2048 MiB   if total_ram >= 24 GiB   (bigger machine, keep more for OS)
            = 1536 MiB   otherwise                (smaller machine, smaller reserve)
ram_budget  = max(avail_ram - os_reserve, 128 MiB)
```

With `--ram-mb N` set, the request is hard-capped so the OS never drops below
1.0 GiB free physical RAM:

```text
ram_budget = min(N * 1 MiB, avail_ram - 1024 MiB)   (floor 128 MiB)
```

`ram_budget` then feeds `RamExpertCache::new(ram_budget, ...)` which fills the
cache with as many experts as fit.

## The VRAM side (Tier 0)

For completeness, the VRAM budget that precedes the RAM budget is:

```text
vram_budget = free_vram - 220 MiB            (auto mode: keep WDDM headroom)
            = min(--vram-mb, free_vram - 180 MiB)   (explicit flag)
```

## Worked headroom profiles

The two configurations named in the issue (16 GB swap and 32 GB swap) with
representative RAM sizes. `MemAvailable` varies with running apps; the table
uses a "light desktop" assumption (≈85% of RAM free as `MemAvailable`).

### 16 GB system, 4 GB swap

| Total RAM | `MemAvailable` (≈) | `os_reserve` | **Tier 1 budget** |
|---|---|---|---|
| 16 GiB | ~13.6 GiB | 1536 MiB | **≈ 12.1 GiB** |

### 32 GB system, 16 GB swap

| Total RAM | `MemAvailable` (≈) | `os_reserve` | **Tier 1 budget** |
|---|---|---|---|
| 32 GiB | ~27.2 GiB | 2048 MiB | **≈ 25.2 GiB** |

### What this means in practice

- **More RAM → more experts in RAM → fewer disk reads.** A 32 GB box holds
  roughly 2× the experts of a 16 GB box, so decode stays faster for a
  larger model without touching the NVMe (the slowest tier).
- **Swap is a safety net, not a budget input.** Because `MemAvailable`
  excludes swap, adding more swap does not directly grow the Tier 1 cache.
  Its role is to absorb spikes so the OS doesn't kill the process; the
  engine's own reserve (1.5–2.0 GiB) already keeps physical RAM headroom.
- **The budget adapts at launch.** If you start the engine with heavy
  workloads already running (low `MemAvailable`), the Tier 1 cache is smaller
  for that run. Relaunch from a clean state to get the larger budget.

## `--ram-mb` for deterministic sizing

On a server where you want a fixed, reproducible Tier 1 size regardless of
what else is running:

```bash
./ferrous-llm run --model model.gguf --ram-mb 8192
```

This caps the cache at 8 GiB (still subject to the 1.0 GiB-free hard cap).
It is the tool to use when you want the benchmark numbers from
`benchmarks/` to be stable across runs.

## Out of scope: `io_uring`

Per the issue's benchmark findings, `io_uring` is **not** part of this
release. `src/direct_io_unix.rs` uses a thread-pool direct-I/O design
(`std` only, up to `MAX_QD` on-demand threads) which already saturates the
NVMe without the added complexity and kernel-version sensitivity of
`io_uring`.
