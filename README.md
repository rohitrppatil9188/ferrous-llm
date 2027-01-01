# FerrousLLM

**A custom, from-scratch Rust AI engine built to run huge local LLMs fast on normal low-VRAM laptops (4 GB–8 GB GPU) on Windows & Linux.**

Most AI tools either choke OS RAM down to `0.00 GB` free when running 16 GB–51 GB models on a 4 GB VRAM / 16 GB RAM laptop, or require hunting through dozens of manual tuning flags to avoid crawling at 1–7 T/s. **FerrousLLM** was built completely from scratch in **pure Rust (0 external crates)** + custom NVIDIA CUDA PTX 8.0 kernels to solve that cleanly out of the box.

- **Tiny & Zero Setup:** Compiles to a single **`~3.2 MB` binary** — no Python, no PyTorch, no Ollama, no `llama.cpp`, and no CUDA Toolkit needed to run it.
- **Now on Windows & Linux x86-64:** Native Direct Unbuffered NVMe I/O on both Windows (`FILE_FLAG_NO_BUFFERING`) and **Linux (`O_DIRECT`**, contributed via [PR #1](https://github.com/rohitrppatil9188/ferrous-llm/pull/1) by `@delandtj`, hitting **`38.8–40.9 T/s`** on 25 GB Qwen3-30B Q6_K on an RTX 4070 Linux laptop — beating Ollama!).
- **13 Model Architectures & 23 GGUF Quantizations:** Now supports **Gemma 2, Gemma 3, Phi-3 / Phi-4, Qwen 3.5 / 3.8, and DeepSeek-V2 / V3 / Moonlight (MLA + 3-Tier MoE)** alongside Llama, Qwen 2/3/4, LFM2/2.5, and GPT-OSS — plus **all 11 low-VRAM I-quants & legacy quants** (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q4_1`, `Q5_1`).
- **Verified Intelligence & Exact Parity:** Matches `llama.cpp b13548` across **170/170** exact tokenizer tests (10 real GGUFs), **46/48** vs `43/48` on our real math/coding/reasoning exam (**12/12** live-executed Python coding tests), and **19/19** automated GPU/CPU/hardening unit tests.
- **Fast Out-of-the-Box & Zero RAM Choking:** Beats `Ollama v0.40.14` by **`1.7×–2.8×`** and default/auto-fit `llama.cpp` by **`2.3×–3.3×`**. Even against manually **47-config peak-tuned `llama.cpp b13548`**, FerrousLLM wins cold starts (`1.14×–2.47×`), 30B–35B diverse TTFT (`1.4×–4.8×`), 25–51 GB multi-turn chat (`+21%–27%`), native cross-drive split streaming (`--ple`), and preserves **`1.0–5.2 GiB` free Windows RAM** where `mmap` drops to `0.00–0.31 GiB`.

![FerrousLLM v0.4.0 Supported Models, 23 Quantizations & Linux Support](benchmarks/v0.4.0_models_and_quants.png)

---

## Supported Model Architectures & Quantizations (`v0.4.0`)

Every newly added architecture and quantization in `v0.4.0` was downloaded as a real GGUF, run end-to-end on a 4 GB RTX 3050 / 16 GB RAM laptop, and verified against `llama.cpp b13548` (raw logs archived in [`benchmarks/raw_logs_part3/`](benchmarks/raw_logs_part3/)).

### Supported Model Architectures (`13` Architectures)

| Architecture (`general.architecture`) | Model Family | Real GGUF Verified | Parity vs `llama.cpp b13548` | Verified Laptop Speed (`RTX 3050 4 GB`, `ctx=1024`) |
| :--- | :--- | :--- | :--- | :--- |
| **`gemma2`** *(New)* | Google Gemma 2 | `gemma-2-2b-it-IQ4_XS` (`1.46 GiB`) | `15/15` SPM tok, **Top-5 `5/5` exact** raw & chat (`391`) | `16.05 T/s`, TTFT `1387 ms`, RAM `208 MiB` |
| **`gemma3`** *(New)* | Google Gemma 3 | `gemma-3-1b-it-Q4_K_M` (`0.75 GiB`) | `15/15` SPM tok, **Top-5 `5/5` exact** raw (`201/233`), Top-3 chat | **`142.63 T/s`** (steady `143.47`), TTFT **`62.9 ms`**, RAM `211 MiB` |
| **`phi3`** *(New)* | Microsoft Phi-3 / Phi-4 | `Phi-4-mini-instruct-Q4_K_M` (`2.32 GiB`) | `15/15` o200k tok, **Top-5 `5/5` exact**, **`218/218` chars 100%** | **`59.59 T/s`** (steady `59.75`), TTFT **`91.8 ms`**, RAM `223 MiB` |
| **`qwen35`** *(New)* | Qwen 3.5 / 3.8 Hybrid-Dense | `Qwen3.5-0.8B-Q4_K_M` (`0.50 GiB`) | `15/15` tok, **`211/211` chars 100%** raw, Top-5 `5/5` chat | **`172.49 T/s`** (steady `180.49`), TTFT **`26.4 ms`**, RAM `741 MiB` |
| **`deepseek2`** *(New — Absorbed MLA)* | DeepSeek-V3 / R1 / Moonlight | `Moonlight-16B-A3B.Q2_K` (`6.13 GiB`) | `15/15` kimi-k2 tok, Top-4 (1tok), **`130/130` chat chars 100%** | **`14.27 T/s`** (steady `15.29`), 3-tier 16B MoE, RAM `2.85 GiB` |
| **`deepseek2`** *(New — Unabsorbed MLA)* | DeepSeek-V2 / V2-Lite + YaRN | `DeepSeek-V2-Lite-Chat.Q2_K` (`5.99 GiB`) | `15/15` tok, **Top-5 `5/5` exact** (1tok), solves `17*23=391` | **`11.46 T/s`** (steady `13.07`), 3-tier 16B MoE, RAM `3.51 GiB` |
| **`qwen4exp`** | Qwen4-35B-A3B (Engram + MTP/DFlash2) | `Qwen4-35B-A3B-UD-Q6_K` (`47.45 GiB`) | `20/20` tok, `11/12` quality exam, native cross-drive `--ple` | **`6.04–6.45 T/s`** cold / **`5.23 T/s`** Div-6 / **`5.40 T/s`** chat |
| **`qwen3moe`** | Qwen3-MoE (e.g., 30B-A3B) | `Qwen3-30B-A3B` (`Q2_K` & `Q6_K`) | `40/40` tok, `23/24` quality exam | **`25.4–29.6 T/s`** (`Q2_K`) / **`6.61 T/s`** cold (`Q6_K`) |
| **`lfm2` / `lfm2moe`** | LiquidAI LFM2 / LFM2.5-MoE | `LFM2.5-8B-A1B-Q6_K` (`6.48 GiB`) | `20/20` tok, **`12/12`** quality exam | **`33.6 T/s`** Div-6 / **`36.0 T/s`** chat (`3.87 GiB` RAM) |
| **`gpt-oss`** | GPT-OSS MoE (MXFP4 + Sinks) | MXFP4 + OAI-SwiGLU + Sinks | Unit-tested + GPU verified | Full 3-tier MoE support |
| **`llama`, `qwen2`, `qwen3`** | Llama / Mistral / SmolLM / Qwen 2 / 3 | Verified across 12+ GGUFs | Exact tokenizer + CPU/GPU parity | Full CUDA Graphs + hybrid GPU/RAM/NVMe streaming |

### Supported GGUF Quantizations (`23` GGML Formats — CPU Rust + CUDA PTX)

| Category | Formats | Notes |
| :--- | :--- | :--- |
| **NEW Ultra-Low-VRAM I-Quants (`9`)** | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, **`IQ4_NL`** *(+ fused MoE CUDA kernels)* | `12/12` real GGUFs Top-1 verified vs `llama.cpp b13548` (incl. HuggingFace `unsloth/Qwen3-0.6B-UD-IQ1_S` Top-5 `5/5` exact); CPU-vs-GPU Q8_1 err `<= 1.88e-6`. |
| **NEW Legacy Quants (`2`)** | `Q4_1`, `Q5_1` | Real-GGUF verified (`139/139` & `138/138` chars exact vs `llama.cpp`). |
| **K-Quants (`5`)** | `Q2_K`, `Q3_K`, `Q4_K` (`Q4_K_M` / `Q4_K_S`), `Q5_K`, `Q6_K` | Hand-tuned 2-row AVX-512 VNNI / AVX2 + fused batched/indirect GPU MoE kernels. |
| **Standard & Float (`7`)** | `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4`, `F16`, `BF16`, `F32` | Full CPU + CUDA PTX support. |

---

## Honest V2 Apples-to-Apples Benchmarks

![FerrousLLM Honest V2 Benchmarks, RAM Headroom & Intelligence Parity](benchmarks/benchmark_v2_comparison.png)

### Windows Laptop — RTX 3050 (4 GB VRAM) + 16 GB RAM
Tested sequentially on AC power (`100%`), exact same `.gguf` files, `ctx=1024`, `temp=0`, `repeat_penalty=1.0`, `6` CPU threads across **Cold Start**, **6 Completely Different Topics (Diverse-6)**, and **4-Turn Chat** (full 47-config `llama.cpp` tuning sweep & raw logs in **[BENCHMARKS_V2.md](BENCHMARKS_V2.md)**):

| Model (Same GGUF) | **FerrousLLM** *(Cold / Diverse-6 / 4-Turn)* | **Peak-Tuned `llama.cpp b13548`** *(47-config best)* | **Fair `Ollama v0.40.14`** *(`use_mmap=true`)* | **Quality Exam (`Ferrous` / `llama.cpp`)** | **Min Free OS RAM (`Ferrous` vs `llama.cpp`)** |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **LFM2.5-8B-A1B** (`6.48 GiB`, native think) | **`27.9`** / **`33.6`** / **`36.0 T/s`** *(RAM `3.87 GiB`)* | `24.5` / `31.1–35.3` / `34.8–38.2 T/s` *(faster TTFT, RAM `7.10 GiB`)* | `12.5` / `12.1` / `13.6 T/s` | **`12/12`** / `11/12` | **`5.24 GiB`** vs `2.51 GiB` |
| **Qwen3-30B-A3B** (`10.49 GiB`, `think=OFF`) | **`23.8`** / **`25.4`** / **`23.7 T/s`** *(Div TTFT **`1.0s`**)* | `15.5` / `20.6` / `21.3 T/s` *(Div TTFT `4.9s`, faster load `5–13s`)* | `10.7` / `13.4` / `14.2 T/s` | **`12/12`** / `11/12` | **`1.46 GiB`** vs `0.57 GiB` |
| **Qwen3-30B-A3B** (`10.49 GiB`, `think=ON`) | Diverse-6: **`29.6 T/s`** *(TTFT **`0.8s`**)* | Diverse-6: `27.3 T/s` *(TTFT `2.1s`)* | Diverse-6: `13.0 T/s` | Matched long CoT | **`2.33 GiB`** vs `0.25 GiB` |
| **Qwen3-30B-Instruct-2507** (`23.37 GiB`, `Q6_K`) | **`6.61`** / `4.71` / **`4.57 T/s`** *(load **`1.5s`**, Div TTFT **`8.0s`**)* | `5.02` / **`4.79`** / `3.59 T/s` *(load `6.9s`, Div TTFT `12.2s`)* | `3.16` / `2.86` / `2.62 T/s` | **`11/12`** / `10/12` | **`1.11 GiB`** vs **`0.00 GiB`** |
| **Qwen4-35B-A3B** (`47.45 GiB`, `UD-Q6_K`, `think=OFF`) | **`6.04`** (`6.45` MTP) / **`5.23`** / **`5.40 T/s`** *(load **`3.2s`**, Chat TTFT **`6.9s`**)* | `2.61` / `5.08` / `4.46 T/s` *(load `11.5s`, Chat TTFT `12.1s`)* | N/A *(runner lacks `qwen4` pre-tok)* | **`11/12`** / **`11/12`** | **`1.06 GiB`** vs `0.14 GiB` |

### Linux x86-64 Community Benchmark — RTX 4070 Laptop (8 GB VRAM) + 32 GB RAM
Measured on Arch Linux (Ryzen AI 9 HX 370, btrfs on NVMe, `O_DIRECT`, 4 diverse prompts, `ctx=1024`, `temp=0`, `--max-tokens 128`) in [PR #1](https://github.com/rohitrppatil9188/ferrous-llm/pull/1) by **`@delandtj`**:

| Model (Same GGUF) | **FerrousLLM v0.4.0 (`O_DIRECT`)** | **Ollama 0.40.25 (Cold First Pass)** | **Ollama 0.40.25 (Warm 3rd Pass)** |
| :--- | :--- | :--- | :--- |
| **Qwen3-30B-Instruct-2507 `Q6_K`** (`23.37 GiB`) | **`38.8 T/s`** avg (**`40.9 T/s`** steady, TTFT `570 ms`, `0.0%` NVMe) | `19.3 T/s` avg (`8.2–28.9`) | `37.0 T/s` avg (faster warm prompt eval) |
| **LFM2.5-8B-A1B `Q6_K`** (`6.48 GiB`, VRAM-resident) | **`110.2 T/s`** single run / **`123.4 T/s`** bench avg (TTFT `51 ms`) | — | — |

---

## System Requirements

- **OS:** **Windows 10/11 (64-bit x86-64)** OR **Linux (64-bit x86-64)** with NVIDIA driver (`libcuda.so` / `nvcuda.dll`).
- **GPU:** Any NVIDIA **GTX 16xx, RTX 20xx, RTX 30xx, RTX 40xx, or RTX 50xx** laptop or desktop GPU.
- **NVIDIA Driver:** Standard driver from **2023 onward (528+ / CUDA 12.0+)** — embeds portable **PTX 8.0 (`sm_75`)** kernels that run on 2023+ laptops *and* auto-JIT natively onto RTX 40xx/50xx GPUs. *(No CUDA Toolkit needed to run a prebuilt binary.)*
- **RAM:** 8 GB–128 GB (automatically scales to your real free VRAM & RAM while preserving OS headroom).
- *(Not supported yet: CPU-only PCs without an NVIDIA GPU, AMD/Intel GPUs, macOS / Apple Silicon, or Windows on ARM.)*

---

## How to Run Local Models

### Option A — Prebuilt Windows Binary (Ready in 60 Seconds)

**Step 1 — Download the prebuilt engine (`~3.2 MB`):**  
Go to [**Releases → v0.4.1**](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.4.1) and download **`ferrous-llm-v0.4.1-win-x64.exe`**.

**Step 2 — Download any supported GGUF model (examples):**
```powershell
mkdir models

# Fast 8B MoE (~34–36 T/s on 4 GB VRAM)
curl.exe -L --progress-bar -o .\models\LFM2.5-8B-A1B-Q6_K.gguf "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main/LFM2.5-8B-A1B-Q6_K.gguf"

# 30B MoE 2-bit (~25–30 T/s on 4 GB VRAM)
curl.exe -L --progress-bar -o .\models\Qwen3-30B-A3B-Q2_K.gguf "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q2_K.gguf"

# Gemma 3 1B (~142 T/s on 4 GB VRAM)
curl.exe -L --progress-bar -o .\models\gemma-3-1b-it-Q4_K_M.gguf "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf"
```

**Step 3 — Chat, Run, or Benchmark:**
```powershell
# 1) Interactive live-streaming chat (recommended!)
.\ferrous-llm-v0.4.1-win-x64.exe chat --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --ctx 1024 --threads 6

# 2) Single prompt
.\ferrous-llm-v0.4.1-win-x64.exe run --model .\models\gemma-3-1b-it-Q4_K_M.gguf --prompt "Explain quantum computing simply." --chat --max-tokens 128 --ctx 1024 --threads 6

# 3) Speed & memory telemetry benchmark
.\ferrous-llm-v0.4.1-win-x64.exe bench --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --max-tokens 64 --ctx 1024 --runs 3 --chat --threads 6
```

*(In chat mode: `/think` toggles reasoning, `/stats` shows speed & cache hit rates, `/clear` resets chat while keeping experts warm in VRAM, `/exit` quits.)*

---

### Option B — Build From Source (Windows & Linux x86-64)

**Prerequisites:**
- [Rust](https://rustup.rs/) (`rustc >= 1.85`, edition 2024)
- **Windows:** Visual Studio C++ Build Tools (MSVC) + NVIDIA CUDA Toolkit (`nvcc`)
- **Linux:** Standard C/C++ toolchain + NVIDIA CUDA Toolkit (`nvcc` auto-discovered via `CUDA_PATH`, `/opt/cuda`, `/usr/local/cuda`, or `PATH`)

```bash
git clone https://github.com/rohitrppatil9188/ferrous-llm.git
cd ferrous-llm

# Build optimized release binary (0 external crates; compiles CUDA PTX automatically)
cargo build --release

# Run full built-in math, quant, tokenizer, MLA, GDN & corrupted-GGUF hardening suite
cargo test --release -- --nocapture

# Launch interactive chat (Windows: .\target\release\ferrous-llm.exe | Linux: ./target/release/ferrous-llm)
./target/release/ferrous-llm chat --model ./models/LFM2.5-8B-A1B-Q6_K.gguf --ctx 1024 --threads 6
```

*(Optional native GPU tuning: set `FERROUS_CUDA_ARCH=sm_86` for RTX 30xx, `sm_89` for RTX 40xx, or `sm_120` for RTX 50xx before `cargo build --release`.)*

---

## Honest Scope & Intentionally Deferred Items

We never claim support for an architecture or quantization until a real GGUF is run end-to-end and parity-checked against `llama.cpp`. Currently deferred to dedicated milestones (all rejected cleanly with helpful errors rather than crashing or printing silent garbage):

- **Vision / Multimodal (`mmproj` / CLIP / SigLIP / Qwen-VL / Gemma-3-VL image input):** Companion text GGUFs run text-only cleanly; `mmproj` projector files exit cleanly with a clear diagnostic until a dedicated zero-dependency vision encoder milestone lands.
- **Gemma 4 (`gemma4`) & `qwen35moe`:** Cleanly rejected until implemented and real-GGUF verified.
- **Larger Unverified Variants:** Gemma 3 4B/12B/27B linear RoPE scaling (`factor=8` on global layers), DeepSeek-V3/R1 `q_lora_rank > 0` / group-limited routing, and untied `qwen35` (e.g., `Qwen3.8-27B`) are code-implemented and unit-tested, but not yet run on those multi-GB GGUFs locally.
- **Dense I-Quant Kernel Speed:** Dense I-quants (`IQ4_XS`, `IQ3_*`, `IQ2_*`, `IQ1_*`) are mathematically verified against `llama.cpp` (`gemma-2-2b-IQ4_XS` runs at `16.05 T/s` on RTX 3050); 2-row warp-LUT micro-optimization is planned next.

---

## Under the Hood: 3-Tier Per-Expert Memory Engine

```
+-----------------------------------------------------------------------+
|  Tier 0 — GPU VRAM (Safe Auto-Budget, ~180+ GB/s GDDR6)               |
|  • Keeps 100% of Attention / MLA / GDN / ShortConv / Shared on GPU    |
|  • Dynamic per-expert LFU/LRU hot-cache across ALL layers             |
|    (achieves 55%–85% VRAM hit rate using only 8%–41% of experts!)     |
+-----------------------------------^-----------------------------------+
                                    | Async PCIe Swap-Demote (0 stalls)
+-----------------------------------v-----------------------------------+
|  Tier 1 — Bounded RAM Cache (AVX-512 VNNI / AVX-VNNI / AVX2 on CPU)   |
|  • Auto-sized to preserve OS RAM headroom (zero swap thrashing!)      |
|  • 4K-aligned slabs act as zero-copy Direct I/O targets               |
+-----------------------------------^-----------------------------------+
                                    | QD=6..32 Overlapped Direct I/O
+-----------------------------------v-----------------------------------+
|  Tier 2 — NVMe SSD Streaming (Win32 NO_BUFFERING / Linux O_DIRECT)    |
|  • Bypasses OS page cache completely (zero RAM bloat!)                |
|  • 5 us GPU shadow-router prefetches Layer l+1 cold misses early      |
|  • Qwen4's 21.8 GB Engram streams directly from SSD (0 MiB RAM/VRAM!) |
+-----------------------------------------------------------------------+
```

On x86-64, the CPU uses AVX-VNNI for `Q8_0` and `Q6_K` rows when AVX2 and
AVX-VNNI are available but the AVX-512 VNNI kernels are not. Detection is
automatic; no CPU-specific build flags are needed.

### Architecture & Engineering Docs
- **[ROADMAP.md](ROADMAP.md)** — **Public 6-Part Roadmap**, shipped milestones, and upcoming engineering tracks
- **[PROJECT_STATE.md](PROJECT_STATE.md)** — Verified `v0.4.0` quantization & architecture matrices, parity proof, adversarial hardening summary, and roadmap
- **[BENCHMARKS_V2.md](BENCHMARKS_V2.md)** — Fair V2 apples-to-apples benchmarks, 47-config `llama.cpp b13548` tuning sweep, fixed Ollama tests, and 48-task Intelligence Parity scorecard
- [DESIGN.md](DESIGN.md) — Engine architecture, memory hierarchy, and hardware roofline analysis
- [CONTRIBUTING.md](CONTRIBUTING.md) — Zero-crate contributor guidelines & Windows/Linux build instructions
- [HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md) & [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) — *(Archived v0.3.0)* Early optimization history

---

## Roadmap & Community

FerrousLLM is developed openly along a **6-Part Public Roadmap** (Parts 1 & 3 shipped, Part 4 Linux port shipped via [PR #1](https://github.com/rohitrppatil9188/ferrous-llm/pull/1) by `@delandtj`; Part 2 OpenAI-compatible `serve` mode, Part 4 CI/polish, Part 5 dense I-quant/TTFT optimization, and Part 6 reproducible benchmarks & v1.0 launch up next):

- **Full Roadmap:** [ROADMAP.md](ROADMAP.md) • [**Live Project Board**](https://github.com/users/rohitrppatil9188/projects/1) • [Milestones](https://github.com/rohitrppatil9188/ferrous-llm/milestones)
- **Community Discussions:** [Roadmap Announcement (#14)](https://github.com/rohitrppatil9188/ferrous-llm/discussions/14) • [Share Your GPU/RAM Benchmarks (#15)](https://github.com/rohitrppatil9188/ferrous-llm/discussions/15) • [Feature & Model Votes (#16)](https://github.com/rohitrppatil9188/ferrous-llm/discussions/16)
- **Contribute:** Browse open [`roadmap`](https://github.com/rohitrppatil9188/ferrous-llm/labels/roadmap) or [`good first issue`](https://github.com/rohitrppatil9188/ferrous-llm/labels/good%20first%20issue) tickets and check [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
