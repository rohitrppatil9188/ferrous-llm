# FerrousLLM

**Run local LLMs larger than your GPU memory and system RAM combined.**

FerrousLLM is a **custom inference engine built from scratch in Rust** for low-VRAM laptops running Windows or Linux.<br>
It pairs **custom NVIDIA CUDA kernels** with CPU workers and direct SSD reads, using **zero external Rust crates**.<br>
Its [three-tier memory system](#how-mixture-of-experts-models-use-memory) spreads the weights of large mixture-of-experts models across **VRAM, system RAM and an NVMe SSD**.

### How the three memory tiers work

A mixture-of-experts model selects a few specialized parts of the network, called experts, for each token. FerrousLLM can run every selected expert without loading the entire model into memory.

- **GPU memory (VRAM)** holds frequently used experts so the GPU can run them immediately.
- **System memory (RAM)** holds more experts. The CPU can run them directly, saving the time it takes to copy their weights to the GPU.
- **NVMe SSD** stores the full model. When a required expert is missing from both caches, FerrousLLM reads its weights directly from the model file.

### What that means on a laptop

We ran **Qwen4-35B (50.95 GB)** on an RTX 3050 laptop with **4 GB of VRAM and 16 GB of RAM**. It generated **5.40 tokens/s** in our four-turn chat test.

On that same RTX 3050 laptop, FerrousLLM generated tokens **2.78× as fast as Ollama** with LFM2.5-8B-A1B Q6_K. Our [six-prompt benchmark](BENCHMARKS_V2.md) measured **33.64 tokens/s** for FerrousLLM, **12.10** for Ollama v0.40.14 and **31.13–35.30** across tuned `llama.cpp` runs at 1,024 tokens of context.

The **3.88 MB Windows executable** supports [13 model architectures and 23 GGUF formats](#supported-model-architectures--quantizations). Bring a supported NVIDIA driver and a model file. No Python, PyTorch, Ollama, `llama.cpp` or CUDA Toolkit required.

[![Linux CI](https://github.com/rohitrppatil9188/ferrous-llm/actions/workflows/linux.yml/badge.svg?branch=main)](https://github.com/rohitrppatil9188/ferrous-llm/actions/workflows/linux.yml) · [Download v0.5.0](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.5.0) · [Coding clients](docs/coding-clients.md) · [Roadmap](ROADMAP.md)

## New in v0.5.0

**Load a model once and use it from your own apps and coding tools.** Start `ferrous-llm serve` and point an OpenAI-compatible client at `http://127.0.0.1:8080/v1`. You can still use `chat`, `run` and `bench` directly in the terminal.

### Local API and tool calling

- **Stream replies.** Use OpenAI-compatible Chat Completions, raw Completions or stateless Responses. The server also supports Anthropic Messages and token counting. Send the conversation history with each request. [See the supported endpoints and limits](docs/coding-clients.md#routes).
- **Choose how OpenCode works.** The [OpenCode configuration](docs/coding-clients.md#opencode-2) adds two agents without changing OpenCode's source. Use `localchat` for text or `localbuild` for coding. When the model requests a file edit or terminal command, OpenCode asks for permission, performs the approved action and sends the result back. FerrousLLM never runs the command itself.
- **Connect other clients.** The [client guide](docs/coding-clients.md#choose-a-client) includes experimental setups for Codex, Claude Code and Hermes. Tool use depends on the checkpoint. Hosted tools, stored Responses, images and WebSockets are outside the supported API subset.

### Longer conversations on limited memory

- **Grow the cache as the conversation grows.** With `--adaptive`, LFM2.5 8B starts with 12 MiB of attention cache for 1,024 positions. A 32K conversation can grow to 384 MiB, leaving more GPU space for experts while the chat is short. The server defaults to 2,048 tokens. LFM2 and Qwen3 support up to 65,536 when the model and memory allow it.
- **Reuse work on follow-ups.** The server can reuse an exact matching prefix when the model state permits it. In the [32K release check](PROJECT_STATE.md#v050-release-verification), it reused **2,036 of 2,062 input tokens** on the follow-up. Add `--batch-prefill` to process new text in blocks. Batching and adaptive placement can change the output.
- **Handle busy periods and interruptions.** One worker generates at a time. A bounded queue limits waiting requests. Disconnecting cancels generation and clears interrupted state. The optional Windows `--thermal-guard` pauses work when the GPU gets hot.
- **Try optional optimizations.** Expert lookahead, spare RAM copies and speculative decoding for eligible dense models are off by default. Their benefits depend on the model and hardware. [See how each experiment works](docs/adaptive-inference.md#experimental-switches).

### What we verified

On Windows, **84 tests passed in each of the debug and release builds**. We tested the OpenAI and Anthropic Python clients with LFM2.5 1.2B. With LFM2.5 8B in OpenCode, `localchat` answered a math question and `localbuild` created a file containing exactly `TULIP`. We checked the file contents separately.

[Linux CI](https://github.com/rohitrppatil9188/ferrous-llm/actions/workflows/linux.yml) runs on GitHub for pull requests targeting `main` and pushes to `main` or release branches. The [v0.5.0 run](https://github.com/rohitrppatil9188/ferrous-llm/actions/runs/53164154371) built the server, checked all four CUDA modules and passed **65 CPU tests**. Live Linux inference still needs an NVIDIA GPU.

### Start a local server on Windows

Download the [Windows x64 executable](https://github.com/rohitrppatil9188/ferrous-llm/releases/download/v0.5.0/ferrous-llm-v0.5.0-win-x64.exe) and [a supported GGUF](#how-to-run-local-models). With the example model in `.\models`, run this in PowerShell.

```powershell
.\ferrous-llm-v0.5.0-win-x64.exe serve --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --ctx-size 32768 --adaptive --batch-prefill --max-queue 1 --api-key local
```

Wait for the server URL. In a second PowerShell window, check the loaded model and send a message.

```powershell
$headers = @{ Authorization = 'Bearer local' }
$api = 'http://127.0.0.1:8080/v1'
$model = (Invoke-RestMethod "$api/models" -Headers $headers).data[0].id
$body = @{
    model = $model
    messages = @(@{ role = 'user'; content = 'What causes tides? Answer in one sentence.' })
    enable_thinking = $false
    max_tokens = 256
} | ConvertTo-Json -Depth 5
$reply = Invoke-RestMethod "$api/chat/completions" -Method Post -ContentType 'application/json' -Headers $headers -Body $body
$reply.choices[0].message.content
```

This short example disables reasoning for the request. With reasoning enabled, a model can use its entire output allowance before sending visible text. Check `finish_reason` and increase the output limit if needed.

Keep this example on localhost. The demonstration key is public. Use Ctrl+C to stop the server. For Linux, [build from source](#option-b--build-from-source-windows--linux-x86-64) and use the [shell examples](#serve-a-model-locally).

![FerrousLLM v0.4.0 Supported Models, 23 Quantizations & Linux Support](benchmarks/v0.4.0_models_and_quants.png)

---

## Supported Model Architectures & Quantizations

Every newly added architecture and quantization in `v0.4.0` was downloaded as a real GGUF, run end-to-end on a 4 GB RTX 3050 / 16 GB RAM laptop, and verified against `llama.cpp b13548` (raw logs archived in [`benchmarks/raw_logs_part3/`](benchmarks/raw_logs_part3/)).

### Supported Model Architectures (`13` Architectures)

| Architecture (`general.architecture`) | Model Family | Real GGUF Verified | Parity vs `llama.cpp b13548` | Verified Laptop Speed (`RTX 3050 4 GB`, `ctx=1024`) |
| :--- | :--- | :--- | :--- | :--- |
| **`gemma2`** | Google Gemma 2 | `gemma-2-2b-it-IQ4_XS` (`1.46 GiB`) | `15/15` SPM tok, **Top-5 `5/5` exact** raw & chat (`391`) | `16.05 T/s`, TTFT `1387 ms`, RAM `208 MiB` |
| **`gemma3`** | Google Gemma 3 | `gemma-3-1b-it-Q4_K_M` (`0.75 GiB`) | `15/15` SPM tok, **Top-5 `5/5` exact** raw (`201/233`), Top-3 chat | **`142.63 T/s`** (steady `143.47`), TTFT **`62.9 ms`**, RAM `211 MiB` |
| **`phi3`** | Microsoft Phi-3 / Phi-4 | `Phi-4-mini-instruct-Q4_K_M` (`2.32 GiB`) | `15/15` o200k tok, **Top-5 `5/5` exact**, **`218/218` chars 100%** | **`59.59 T/s`** (steady `59.75`), TTFT **`91.8 ms`**, RAM `223 MiB` |
| **`qwen35`** | Qwen 3.5 / 3.8 Hybrid-Dense | `Qwen3.5-0.8B-Q4_K_M` (`0.50 GiB`) | `15/15` tok, **`211/211` chars 100%** raw, Top-5 `5/5` chat | **`172.49 T/s`** (steady `180.49`), TTFT **`26.4 ms`**, RAM `741 MiB` |
| **`deepseek2`** *(Absorbed MLA)* | DeepSeek-V3 / R1 / Moonlight | `Moonlight-16B-A3B.Q2_K` (`6.13 GiB`) | `15/15` kimi-k2 tok, Top-4 (1tok), **`130/130` chat chars 100%** | **`14.27 T/s`** (steady `15.29`), 3-tier 16B MoE, RAM `2.85 GiB` |
| **`deepseek2`** *(Unabsorbed MLA)* | DeepSeek-V2 / V2-Lite + YaRN | `DeepSeek-V2-Lite-Chat.Q2_K` (`5.99 GiB`) | `15/15` tok, **Top-5 `5/5` exact** (1tok), solves `17*23=391` | **`11.46 T/s`** (steady `13.07`), 3-tier 16B MoE, RAM `3.51 GiB` |
| **`qwen4exp`** | Qwen4-35B-A3B (Engram + MTP/DFlash2) | `Qwen4-35B-A3B-UD-Q6_K` (`47.45 GiB`) | `20/20` tok, `11/12` quality exam, native cross-drive `--ple` | **`6.04–6.45 T/s`** cold / **`5.23 T/s`** Div-6 / **`5.40 T/s`** chat |
| **`qwen3moe`** | Qwen3-MoE (e.g., 30B-A3B) | `Qwen3-30B-A3B` (`Q2_K` & `Q6_K`) | `40/40` tok, `23/24` quality exam | **`25.4–29.6 T/s`** (`Q2_K`) / **`6.61 T/s`** cold (`Q6_K`) |
| **`lfm2` / `lfm2moe`** | LiquidAI LFM2 / LFM2.5-MoE | `LFM2.5-8B-A1B-Q6_K` (`6.48 GiB`) | `20/20` tok, **`12/12`** quality exam | **`33.6 T/s`** Div-6 / **`36.0 T/s`** chat (`3.87 GiB` RAM) |
| **`gpt-oss`** | GPT-OSS MoE (MXFP4 + Sinks) | MXFP4 + OAI-SwiGLU + Sinks | Unit-tested + GPU verified | Full 3-tier MoE support |
| **`llama`, `qwen2`, `qwen3`** | Llama / Mistral / SmolLM / Qwen 2 / 3 | Verified across 12+ GGUFs | Exact tokenizer + CPU/GPU parity | Full CUDA Graphs + hybrid GPU/RAM/NVMe streaming |

### Supported GGUF Quantizations (`23` GGML Formats — CPU Rust + CUDA PTX)

| Category | Formats | Notes |
| :--- | :--- | :--- |
| **Ultra-Low-VRAM I-Quants (`9`)** | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, **`IQ4_NL`** *(+ fused MoE CUDA kernels)* | `12/12` real GGUFs Top-1 verified vs `llama.cpp b13548` (incl. HuggingFace `unsloth/Qwen3-0.6B-UD-IQ1_S` Top-5 `5/5` exact); CPU-vs-GPU Q8_1 err `<= 1.88e-6`. |
| **Legacy Quants (`2`)** | `Q4_1`, `Q5_1` | Real-GGUF verified (`139/139` & `138/138` chars exact vs `llama.cpp`). |
| **K-Quants (`5`)** | `Q2_K`, `Q3_K`, `Q4_K` (`Q4_K_M` / `Q4_K_S`), `Q5_K`, `Q6_K` | Hand-tuned 2-row AVX-512 VNNI / AVX2 + fused batched/indirect GPU MoE kernels. |
| **Standard & Float (`7`)** | `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4`, `F16`, `BF16`, `F32` | Full CPU + CUDA PTX support. |

---

## Historical V2 CLI benchmarks

These runs used a 1,024-token window. A coding client sends additional instructions, tools and history. Compare prompt time, generation speed and completed actions separately. **Min Free OS RAM** is the lowest amount of system RAM still available during a run. Both Windows engines started on the same 16 GB laptop.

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

### Option A — Prebuilt Windows Binary

**Step 1 — Download the engine**

Get `ferrous-llm-v0.5.0-win-x64.exe` and `SHA256SUMS.txt` from [v0.5.0](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.5.0). Compare `(Get-FileHash .\ferrous-llm-v0.5.0-win-x64.exe).Hash` with the listed SHA-256 before running it.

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
.\ferrous-llm-v0.5.0-win-x64.exe chat --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --ctx 1024 --threads 6

# 2) Single prompt
.\ferrous-llm-v0.5.0-win-x64.exe run --model .\models\gemma-3-1b-it-Q4_K_M.gguf --prompt "Explain quantum computing simply." --chat --max-tokens 128 --ctx 1024 --threads 6

# 3) Speed & memory telemetry benchmark
.\ferrous-llm-v0.5.0-win-x64.exe bench --model .\models\LFM2.5-8B-A1B-Q6_K.gguf --max-tokens 64 --ctx 1024 --runs 3 --chat --threads 6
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

### Serve a model locally

Start the Windows executable above or use this example with a source build. The two commands below for chat and raw completions use the model ID from `/v1/models`.

```sh
./target/release/ferrous-llm serve --model ./models/LFM2.5-8B-A1B-Q6_K.gguf --host 127.0.0.1 --port 8080 --ctx-size 2048 --max-queue 4 --api-key local
```

Wait for the server URL. In a second terminal, use the model ID from `/v1/models` (the GGUF filename without its last extension). On Windows use `curl.exe` in PowerShell 7.

```sh
curl -H 'Authorization: Bearer local' http://127.0.0.1:8080/health
curl -H 'Authorization: Bearer local' http://127.0.0.1:8080/v1/models
curl -N -H 'Authorization: Bearer local' http://127.0.0.1:8080/v1/chat/completions --json '{"model":"LFM2.5-8B-A1B-Q6_K","enable_thinking":false,"messages":[{"role":"user","content":"Explain tidal power briefly."}],"max_completion_tokens":256,"stream":true}'
curl -H 'Authorization: Bearer local' http://127.0.0.1:8080/v1/completions --json '{"model":"LFM2.5-8B-A1B-Q6_K","prompt":"The capital of Japan is","temperature":0,"max_tokens":16,"stream":false}'
```

The official OpenAI Python SDK can use the local URL directly. Python is optional and runs only on the client.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
model = client.models.list().data[0].id
messages = [{"role": "user", "content": "What is a transformer in electrical engineering?"}]
first = client.chat.completions.create(model=model, messages=messages, temperature=0, extra_body={"enable_thinking": False})
messages.append(first.choices[0].message.model_dump(exclude_none=True))
messages.append({"role": "user", "content": "Give one practical example."})
for part in client.chat.completions.create(model=model, messages=messages, stream=True, extra_body={"enable_thinking": False}):
    if part.choices:
        print(part.choices[0].delta.content or "", end="", flush=True)
```

- Send the full conversation each time. Leading system and developer instructions are combined in order. Consecutive user messages, including a compaction instruction, stay together. Text content and text parts are supported. Use `enable_thinking` or `chat_template_kwargs.enable_thinking` for templates with a reasoning switch. Chat Completions separates tagged output into `reasoning_content` and `content`.
- The Chat Completions and Completions routes accept `temperature`, `top_p`, `seed`, one of `max_tokens` or `max_completion_tokens`, and up to four stop strings. The default generation limit is 512 tokens or the remaining context, whichever is smaller. Explicit limits must fit. Streaming uses SSE through `data: [DONE]`. Request `stream_options.include_usage` for a final usage chunk.
- One loaded model serves one generation at a time. Validated requests enter a FIFO with up to 32 waiting slots (default 4, zero disables waiting). A full queue returns 429 and a retry delay. Low headroom or exhausted HTTP readers return 503. Check `/health` for free MiB, active work and queue depth. Disconnecting stops work at a model step boundary. Ctrl+C stops the server.
- By default the server fixes expert placement and adds CPU results in expert order for repeatability. Chat replays one token at a time. On LFM2 and Qwen3, `--batch-prefill` groups full blocks before the first assistant turn. Raw completions use batched prefill. Normal CLI inference keeps its own scheduling.
- For interactive use, `--adaptive` starts the conversation cache small, grows it on demand and moves frequently used experts to the GPU. RAM capacity can change as other apps open and close. Add `--batch-prefill` to batch new input across turns. These options can change numerical results and generated text, even at temperature zero. Leave both off for the default reproducible mode. See [Adaptive inference](docs/adaptive-inference.md) for memory requirements, measurements and experimental options.
- `--ctx-size` (alias `--ctx`) defaults to 2048. The ceilings are 65536 for LFM2 and Qwen3, 2048 for Qwen4 and 8192 otherwise. Model metadata and memory can impose lower limits. A model with a 40960-token window stays at that limit. Check `context_length` on `/health` or `/v1/models`. Use `--ram-mb` and `--vram-mb` to reduce cache budgets. See [memory and timing](docs/coding-clients.md#memory-and-timing) for long-context behavior, cache reuse and safety limits.
- Use fixed-length HTTP/1.1 bodies up to 1 MiB, one completion per request. Rendered prompts and tokenizer work have separate bounds. Connections close after the response. Images, chunked request bodies and TLS are unsupported. Loopback is the default. An API key is optional on loopback and required elsewhere. The sample key is for local testing only. Keep unencrypted traffic on a trusted machine.
- [Connect a coding client](docs/coding-clients.md) for function tools, stateless OpenAI Responses and Anthropic Messages. The client owns permissions and executes tools. FerrousLLM never executes a generated command.
- To run the live checks, start a dedicated instance with `--max-queue 1 --api-key local`. Install `openai` in a separate Python environment and run `python scripts/test_serve.py`. The checks submit real requests, including an intentional overload and client disconnect.

---

## Honest Scope & Intentionally Deferred Items

We never claim support for an architecture or quantization until a real GGUF is run end-to-end and parity-checked against `llama.cpp`. Currently deferred to dedicated milestones (all rejected cleanly with helpful errors rather than crashing or printing silent garbage):

- **Vision / Multimodal (`mmproj` / CLIP / SigLIP / Qwen-VL / Gemma-3-VL image input):** Companion text GGUFs run text-only cleanly; `mmproj` projector files exit cleanly with a clear diagnostic until a dedicated zero-dependency vision encoder milestone lands.
- **Gemma 4 (`gemma4`) & `qwen35moe`:** Cleanly rejected until implemented and real-GGUF verified.
- **Larger Unverified Variants:** Gemma 3 4B/12B/27B linear RoPE scaling (`factor=8` on global layers), DeepSeek-V3/R1 `q_lora_rank > 0` / group-limited routing, and untied `qwen35` (e.g., `Qwen3.8-27B`) are code-implemented and unit-tested, but not yet run on those multi-GB GGUFs locally.
- **Dense I-Quant Kernel Speed:** Dense I-quants (`IQ4_XS`, `IQ3_*`, `IQ2_*`, `IQ1_*`) are mathematically verified against `llama.cpp` (`gemma-2-2b-IQ4_XS` runs at `16.05 T/s` on RTX 3050); 2-row warp-LUT micro-optimization is planned next.

---

## How mixture-of-experts models use memory

| Where | What happens during inference |
| --- | --- |
| GPU memory | CUDA runs the attention and model kernels. With `--adaptive`, the attention cache can reclaim space from the GPU expert cache as the conversation grows. |
| System RAM | CPU workers can compute experts held in RAM. The adaptive server can shrink the cache to protect OS headroom. With `--backing`, a matching RAM copy can save a return transfer when the GPU evicts an expert. |
| NVMe SSD | The GGUF stays on disk. The engine reads missing weights through Windows unbuffered I/O or Linux `O_DIRECT` where supported. A missed prediction still triggers the required read. |

The actual router always selects the experts. [Experimental lookahead and speculation](docs/adaptive-inference.md#experimental-switches) default to off. Extra movement can outweigh any savings, so check end-to-end time and the answer on your hardware.

On x86-64, the CPU uses AVX-VNNI for `Q8_0` and `Q6_K` rows when AVX2 and
AVX-VNNI are available but the AVX-512 VNNI kernels are not. Detection is
automatic; no CPU-specific build flags are needed.

### Architecture & Engineering Docs
- **[ROADMAP.md](ROADMAP.md)** — **Public 6-Part Roadmap**, shipped milestones, and upcoming engineering tracks
- **[PROJECT_STATE.md](PROJECT_STATE.md)** — v0.5.0 release checks and historical architecture, quantization and benchmark matrices
- **[BENCHMARKS_V2.md](BENCHMARKS_V2.md)** — Fair V2 apples-to-apples benchmarks, 47-config `llama.cpp b13548` tuning sweep, fixed Ollama tests, and 48-task Intelligence Parity scorecard
- [DESIGN.md](DESIGN.md) — Engine architecture, memory hierarchy, and hardware roofline analysis
- [CONTRIBUTING.md](CONTRIBUTING.md) — Zero-crate contributor guidelines & Windows/Linux build instructions
- [HEAD_TO_HEAD_BENCHMARK.md](HEAD_TO_HEAD_BENCHMARK.md) & [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) — *(Archived v0.3.0)* Early optimization history

---

## Roadmap & Community

The [six-part roadmap](ROADMAP.md) tracks the released local server, client verification, automated Linux checks, model support and performance work. The Linux port started with [PR #1](https://github.com/rohitrppatil9188/ferrous-llm/pull/1) by @delandtj.

- **Full Roadmap:** [ROADMAP.md](ROADMAP.md) • [**Live Project Board**](https://github.com/users/rohitrppatil9188/projects/1) • [Milestones](https://github.com/rohitrppatil9188/ferrous-llm/milestones)
- **Community Discussions:** [Roadmap Announcement (#14)](https://github.com/rohitrppatil9188/ferrous-llm/discussions/14) • [Share Your GPU/RAM Benchmarks (#15)](https://github.com/rohitrppatil9188/ferrous-llm/discussions/15) • [Feature & Model Votes (#16)](https://github.com/rohitrppatil9188/ferrous-llm/discussions/16)
- **Contribute:** Browse open [`roadmap`](https://github.com/rohitrppatil9188/ferrous-llm/labels/roadmap) or [`good first issue`](https://github.com/rohitrppatil9188/ferrous-llm/labels/good%20first%20issue) tickets and check [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE).
