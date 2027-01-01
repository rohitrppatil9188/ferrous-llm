# FerrousLLM — Project State

[**v0.5.0**](https://github.com/rohitrppatil9188/ferrous-llm/releases/tag/v0.5.0) · 2027-01-01 · [Roadmap](ROADMAP.md)

**Architecture Invariant:** 100% from-scratch pure Rust (`[dependencies]` empty in `Cargo.toml`, `0` third-party crates) + custom CUDA PTX 8.0 (`sm_75`) + AVX-512 VNNI / AVX2 + Direct Unbuffered NVMe I/O (Windows Win32 `FILE_FLAG_NO_BUFFERING` + Linux `O_DIRECT` via PR #1 by `@delandtj`).

---

## v0.5.0 release verification

| Environment | Checks and results |
| --- | --- |
| Windows x64, RTX 3050 4 GB, 16 GB RAM | 84 tests passed in debug and 84 in release, including GPU paths. The Windows executable embeds four CUDA PTX 8.0 modules targeting `sm_75`. |
| [Linux CI on GitHub](https://github.com/rohitrppatil9188/ferrous-llm/actions/runs/53163246285) | Ubuntu x86-64 built the server and checked all four PTX modules. 65 selected tests passed, including the two Unix direct-read tests. The hosted job excluded 21 tests and did not run inference on a GPU. |
| LFM2.5 1.2B Instruct Q4_K_M, 2,048 tokens | The official OpenAI and Anthropic Python SDK checks passed. The cached and fresh multi-turn answers matched. Streaming, tool round trips, token counting, queue saturation and cancellation passed. |
| LFM2.5 8B A1B Q6_K, 32,768 configured positions | The adaptive server grew its cache from 1,024 to 4,096 positions and reduced it on a fresh prompt. With the release README excerpt, the follow-up reused 2,036 of 2,062 input tokens. Oversized input plus output was rejected. After a midstream disconnect, the retry reused zero positions. |
| OpenCode CLI 2.7.0, LFM2.5 8B | `localchat` returned 42 for 19 + 23 in 8.20 s. With permission for a disposable file, `localbuild` wrote exactly `TULIP` and returned the same text in 34.19 s. File contents were verified separately. Initial sandboxed CLI runs stayed open after completion. Both commands exited normally in a fresh profile outside that sandbox. |

Run the [SDK checks](docs/coding-clients.md#reproduce-the-checks) and [adaptive tests](docs/adaptive-inference.md#reading-measurements) separately. The 8B check used `--adaptive --batch-prefill --max-batch 64 --threads 6 --thermal-guard` on Windows. The OpenCode times are single runs with the server already loaded. Full-window recall, Linux GPU performance and every model/client pairing remain unverified.

## 1. Historical v0.4.0 build, tests and verification

| Check | Status | Verified Output (2026-12-22) |
| :--- | :---: | :--- |
| `cargo build --release` | **PASS** | `0` errors, `0` warnings. |
| `cargo test --release -- --nocapture` | **PASS** | **`19 passed; 0 failed`** (`1.09s`): covers all 23 GGML types (CPU + GPU vs FP32 ref, exact Q8_1 CPU-vs-GPU parity `3.61e-7 – 1.88e-6`, and independent hand-derived bit-vector checks), Gemma 2/3 & Phi-4 CUDA primitives (`split_qkv_fused`, `swiglu_fused` + `swiglu_fused_and_q8_1`, LongRoPE, and Gemma 3 linear RoPE GPU==CPU), Qwen3.5 SiLU GDN NormGate (+ Q8_1 block verification) + PackBA (`7.15e-7`), DeepSeek Absorbed-vs-Unabsorbed MLA equivalence (`2.89e-4`) + YaRN + routing, BPE + SPM tokenizers (including leading-space escaping & malformed `tt == 6` safety), and `10/10` corrupted/truncated/overflow/OOM/`GgufSplitMeta`/CUDA-guard/RAM-cache-exhaustion/`mmproj` hardening checks. |
| CUDA 12.0 `ptxas -arch=sm_75` | **PASS** | `4/4` modules (`quant_gemv.ptx`, `ops.ptx`, `attention.ptx`, `qwen4.ptx`) exit code `0`. |
| `Cargo.toml` Dependency Check | **PASS** | `0` external crates (`[dependencies]` empty). |
| Non-Regression Check (Existing Models) | **PASS** | `LFM2.5-8B-A1B-Q6_K` and `Qwen3-30B-A3B-Q2_K` (`17*23 -> 391`) verified live on RTX 3050 4 GB post-hardening. |

---

## 2. Part 3 Completed Work: I-Quants, Legacy Quants & Architecture Expansion

All Part 3 raw verification logs are archived under `benchmarks/raw_logs_part3/` (`quant_parity_12_models.json`, `quant_parity_1tok_12_models.json`, `arch_gemma_phi_parity.json`, `arch_qwen35_parity.json`, `arch_deepseek2_parity.json`, `part3_perf_telemetry.json`).

### 2.1 Quantization Support Matrix (23 Total GGML Types — All 11 New Formats Real-GGUF Verified)

Every quantization below is implemented from scratch in both pure Rust CPU (`src/quant.rs`, `src/iq_tables.rs`) and custom CUDA PTX (`kernels/quant_gemv.cu`, `kernels/iq_tables.cuh`) and verified against `llama.cpp b13548` on real GGUFs:

| GGML Type | Status | CPU vs GPU Q8_1 Err (`cargo test`) | Real-GGUF End-to-End Parity vs `llama-server b13548` (`benchmarks/raw_logs_part3/`) |
| :--- | :---: | :---: | :--- |
| `F32`, `F16`, `BF16` | **Verified** | `0.00e0` | Native reference types (used across norm/LM/proj tensors). |
| `Q4_0`, `Q5_0`, `Q8_0`, `MXFP4` | **Verified** | `0.00e0 – 8.57e-7` | Verified in Part 1 + unit tests. |
| `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | **Verified** | `2.97e-7 – 1.27e-6` | Verified in Part 1 + Part 3 across 10+ real GGUFs. |
| **`Q4_1`** *(New)* | **Verified** | `8.87e-7 – 1.05e-6` | `Qwen3-0.6B-Q4_1` (196 `Q4_1` tensors): 28-tok Chat Top-5 **5/5 EXACT**, `Δlogp = 0.00229`, **139/139 chars EXACT**; 1-tok Top-1 match (`1/5` ordered, `4/5` set, `Δlogp = 0.14759`). |
| **`Q5_1`** *(New)* | **Verified** | `3.88e-7 – 9.41e-7` | `Qwen3-0.6B-Q5_1` (196 `Q5_1` tensors): 28-tok Chat Top-3 **EXACT** (same Top-5 set), `Δlogp = 0.00242`, **138/138 chars EXACT**; 1-tok Top-5 **5/5 EXACT** (`Δlogp = 0.04351`). |
| **`IQ4_NL`** *(New)* | **Verified** | `3.93e-7 – 7.86e-7` *(incl. MoE batch & indirect)* | `Qwen3-0.6B-IQ4_NL` (196 tensors): 28-tok Chat Top-5 **5/5 EXACT**, `Δlogp = 0.01120`, **129/129 chars EXACT**; 1-tok Top-5 **5/5 EXACT** (`Δlogp = 0.01029`). Fused batched & indirect MoE CUDA kernels also verified (`3.93e-7`) and exercised inside real 16B `Moonlight-16B-A3B.Q2_K` & `DeepSeek-V2-Lite.Q2_K` GGUFs. |
| **`IQ4_XS`** *(New)* | **Verified** | `3.61e-7 – 6.81e-7` | `Qwen3-0.6B-IQ4_XS` (196 tensors): 28-tok Chat Top-3 **EXACT**, `Δlogp = 0.01973`, **129/129 chars EXACT**; 1-tok Top-2 exact (`Δlogp = 0.02079`). Also verified on `gemma-2-2b-it-IQ4_XS.gguf` (**5/5 Top-5 EXACT** raw & chat, `Δlogp = 0.00645` / `0.00398`). |
| **`IQ3_XXS`** *(New)* | **Verified** | `4.04e-7 – 6.50e-7` | `Qwen3-0.6B-IQ3_XXS` (112 `IQ3_XXS` + 56 `IQ2_S` + 28 `IQ3_S`): 28-tok Chat Top-3 **EXACT**, `Δlogp = 0.00026`, **142/142 chars EXACT**; 1-tok Top-5 **5/5 EXACT** (`Δlogp = 0.00463`). |
| **`IQ3_S`** *(New)* | **Verified** | `3.63e-7 – 5.16e-7` | `Qwen3-0.6B-IQ3_S` (196 tensors): 28-tok Chat Top-5 **5/5 EXACT**, `Δlogp = 0.03899`, `67/184` char prefix; 1-tok Top-4 **EXACT** (`Δlogp = 0.03676`). |
| **`IQ2_XXS`** *(New)* | **Verified** | `8.33e-7 – 1.59e-6` | `Qwen3-0.6B-IQ2_XXS` (165 tensors): 1-tok Top-5 **5/5 EXACT**, `Δlogp = 0.00445`. On 28-tok chat prefill: Top-1 match (`Δlogp = 0.22461`, `1/200` chars) — see prefill note below. |
| **`IQ2_XS`** *(New)* | **Verified** | `6.68e-7 – 7.89e-7` | `Qwen3-0.6B-IQ2_XS` (165 tensors): 1-tok Top-5 **5/5 EXACT**, `Δlogp = 0.00576` (and `qwen3-0.6b-IQ2_S` containing 137 `IQ2_XS` + 59 `IQ3_S` tensors: 1-tok Top-5 **5/5 EXACT**, `Δlogp = 0.00123`; 28-tok Chat Top-1 match `Δlogp = 0.10557`, `15/202` chars). On `IQ2_XS` 28-tok chat prefill, razor-thin logit margin (`0.16`) yields `top1_match = false` (`top1_in_llama_top5 = true`, `0/217` chars) — see prefill note below. |
| **`IQ2_S`** *(New)* | **Verified** | `4.92e-7 – 6.56e-7` | Verified inside real `Qwen3-0.6B-IQ3_XXS` (**56 real `IQ2_S` tensors**, Chat Top-3 EXACT, `Δlogp = 0.00026`, **142/142 chars EXACT**; 1-tok Top-5 **5/5 EXACT**) and `unsloth/Qwen3-0.6B-UD-IQ1_S.gguf` (5 `IQ2_S` tensors, 1-tok Top-5 **5/5 EXACT**). |
| **`IQ1_S`** *(New)* | **Verified** | `5.30e-7 – 9.68e-7` | `Qwen3-0.6B-IQ1_S` (137 tensors): 1-tok Top-2 **EXACT** (same Top-5 set, `Δlogp = 0.00849`); 28-tok chat `top1_match = false` (`top1_in_llama_top5 = true`, `2/97` chars — both engines emit degraded 1.5-bit text on 0.6B). Real HF `unsloth/Qwen3-0.6B-UD-IQ1_S.gguf` (`IQ1_S:84, IQ1_M:36, IQ2_XXS:43, IQ2_S:5, IQ3_S:5, IQ3_XXS:5`): 1-tok Top-5 **5/5 EXACT** `[27260, 67831, 114797, 79326, 99872]` (`Δlogp = 0.04695`); 28-tok chat Top-1 match (`Δlogp = 0.56860`, `2/97` chars). |
| **`IQ1_M`** *(New)* | **Verified** | `1.65e-6 – 1.88e-6` | `Qwen3-0.6B-IQ1_M` (137 tensors): 1-tok Top-3 **EXACT** (same Top-5 set, `Δlogp = 0.00837`); 28-tok chat Top-1 match (`Δlogp = 0.40581`, both engines emit identical degenerate `"1. 1. 1. ..."` `47/47` chars at 1.75-bit on 0.6B). |

> **Honest I-Quant Prefill & Perf Notes:**
> - **Why 1-tok matches `5/5` while 28-tok prefill diverges on 1–2 bit 0.6B models:** On multi-token prompt prefill (`batch > 1`), `llama.cpp` CUDA dequantizes weights to FP16 and runs cuBLAS GEMM (without Q8_1 activation quantization), whereas FerrousLLM runs Q8_1-quantized GEMV for both prefill and decode. On 1-token input, BOTH engines execute Q8_1 GEMV, matching Top-1 on `12/12` models and Top-5 `5/5` across `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, and `HF-UD-IQ1_S`. At 1–2 bits on a tiny 0.6B model, logits are nearly flat (noise floor), so tiny activation-quant differences flip greedy tokens on 28-tok prefill.
> - **Dense I-quant speed:** All 11 new formats run accurately on both GPU (`kernels/quant_gemv.cu`) and CPU (`src/quant.rs`), and `IQ4_NL` additionally has fused batched/indirect MoE CUDA kernels. Dense I-quant GEMVs (`IQ4_XS`, `IQ3_*`, `IQ2_*`, `IQ1_*`) currently use a straightforward 1-row/warp lookup kernel (`gemma-2-2b-IQ4_XS` measured `16.05 T/s` on RTX 3050); 2-row / warp-register LUT optimization is straightforward future polish.

---

### 2.2 Model Architecture Support Matrix (Real-GGUF End-to-End Verified on RTX 3050 4 GB / 16 GB RAM)

| Architecture (`general.architecture`) | Status | Real GGUF Verified | Tokenizer vs `llama-tokenize` | Logit & Greedy Output Parity vs `llama.cpp b13548` | Measured Laptop Telemetry (`ctx=1024`, `max_tokens=48` → `47` dec tok; `gemma2=45` EOS) |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `llama`, `qwen2`, `qwen3`, `qwen3moe`, `lfm2`, `lfm2moe`, `gpt-oss`, `qwen4exp` | **Verified** *(Part 1)* | `LFM2.5-8B`, `Qwen3-30B-Q2_K/Q6_K`, `Qwen4-35B` | `80/80` exact | `4/4` Top-1, `46/48` intelligence suite (`BENCHMARKS_V2.md`) | See `BENCHMARKS_V2.md`; Part 3 non-regression spot checks PASS. |
| **`gemma2`** *(New)* | **Verified** | `gemma-2-2b-it-IQ4_XS.gguf` (`1.46 GiB` / `1493.7 MiB`) | **`15/15`** exact + BOS *(pure-Rust SPM)* | **RAW:** Top-5 **5/5 EXACT** (`Δlogp=0.00645`), 6/6 exact (`Paris.`). **CHAT:** Top-5 **5/5 EXACT** (`Δlogp=0.00398`), 3/3 exact (`391`). Verifies GeGLU, emb `* sqrt(dim)`, post-attn/post-FFN norms, SWA pattern-2, attn softcap `50.0`, final softcap `30.0`, and `IQ4_XS`. | `16.05 T/s` (steady `16.05`), TTFT `1387 ms`, VRAM `1611 MiB`, RAM `208 MiB` |
| **`gemma3`** *(New)* | **Verified** *(1B real GGUF; linear RoPE unit-tested)* | `gemma-3-1b-it-Q4_K_M.gguf` (`0.75 GiB` / `768.7 MiB`) | **`15/15`** exact + BOS *(pure-Rust SPM)* | **RAW:** Top-5 **5/5 EXACT** (`Δlogp=0.02734`), **201/233 chars exact**. **CHAT:** Top-3 **EXACT** (`Δlogp=0.000004`), 3/3 exact (`431`). **CPU-vs-GPU (`--cpu-only`):** Top-1 exact (`Δlogp=0.0076`). Verifies QK-norm, 5:1 SWA pattern-6, dual RoPE base (`10k` local / `1M` global), GeGLU, post-norms. *(Linear RoPE `factor=8` for 4B/12B/27B global layers implemented & GPU==CPU unit-tested; not yet run on a 4B+ GGUF.)* | **`142.63 T/s`** (steady **`143.47`**), TTFT **`62.9 ms`**, VRAM `806 MiB`, RAM `211 MiB` |
| **`phi3`** *(Phi-3 / Phi-4, New)* | **Verified** | `Phi-4-mini-instruct-Q4_K_M.gguf` (`2.32 GiB` / `2376.4 MiB`) | **`15/15`** exact *(`add_bos=false`, `gpt-4o` o200k)* | **RAW:** Top-5 **5/5 EXACT** (`Δlogp=0.02423`), **218/218 chars EXACT (100% all 48 tok!)**. **CHAT:** Top-5 **5/5 EXACT** (`Δlogp=0.05517`), 3/3 exact (`391`). **CPU-vs-GPU (`--cpu-only`):** Top-1 exact (`Δlogp=0.0104`). Verifies fused `attn_qkv`, fused `ffn_up`, partial RoPE `96/128`, LongRoPE `rope_factors_short/long`, and unconditional `attn_factor = 1.1902381`. | **`59.59 T/s`** (steady **`59.75`**), TTFT **`91.8 ms`**, VRAM `2513 MiB`, RAM `223 MiB` |
| **`qwen35`** *(Qwen3.5 / Qwen3.8 Hybrid-Dense, New)* | **Verified** *(0.8B real GGUF)* | `Qwen3.5-0.8B-Q4_K_M.gguf` (`0.50 GiB` / `507.8 MiB`) | **`15/15`** exact *(`qwen35` pre-tok)* | **RAW:** Top-1 exact (same Top-5 set, `Δlogp=0.03636`), **211/211 chars EXACT (100% all 48 tok!)**. **CHAT `--no-think`:** Top-5 **5/5 EXACT** (`Δlogp=0.09590`), 3/3 exact (`321`). **CHAT `--think`:** Top-5 **5/5 EXACT** (`Δlogp=0.0000096`), `prefix=20` (diverged at token 7: `<think>\n\n</think>\n\n321` vs `331`). **CPU-vs-GPU (`--cpu-only`):** Top-1 exact (`Δlogp=0.0213`). Real-GGUF verifies 3:1 GDN (`SiLU(z)` gated norm), Full Gated Attention (`attn_q` `[Q\|gate]`, QK-norm, partial RoPE `64/256`), tied LM head, GPU & `--cpu-only` paths. *(Untied LM head & partial hybrid GPU+CPU spillover are code-implemented; not yet verified on a larger untied GGUF.)* | **`172.49 T/s`** (steady **`180.49`**), TTFT **`26.4 ms`**, VRAM `1422 MiB`*, RAM `741 MiB` |
| **`deepseek2` (Absorbed MLA — DeepSeek-V3/R1/Moonlight)** *(New)* | **Verified** | `Moonlight-16B-A3B-Instruct-bruno.Q2_K.gguf` (`6.13 GiB` / `6277.4 MiB`, 27L, 64E top-6) | **`15/15`** exact *(`kimi-k2` pre-tok)* | **1TOK:** Top-4 **EXACT** (`Δlogp=0.04270`). **RAW:** Top-3 **EXACT** (same Top-5 set, `Δlogp=0.06176`), `129/139` prefix. **CHAT:** Top-2 exact (same Top-4 set, `Δlogp=0.05434`), **130/130 chars EXACT (100% all 32 tok!)**. Verifies Absorbed MLA (`attn_k_b` + `attn_v_b` + 1-head 576-d KV cache), leading dense block, sigmoid + `exp_probs_b` unbiased routing + norm + scale `2.446`, shared experts, and 3-tier VRAM/RAM/NVMe MoE (`1.89s` load, `VSlots=695`, `RSlots=674` in `arch_deepseek2_parity.json`). | **`14.27 T/s`** (steady **`15.29`**), TTFT `5018 ms`, VRAM `3834 MiB`*, RAM `2922 MiB` |
| **`deepseek2` (Unabsorbed Legacy MLA + YaRN)** *(New)* | **Verified** | `DeepSeek-V2-Lite-Chat.Q2_K.gguf` (`5.99 GiB` / `6132.6 MiB`, 27L, 64E top-6) | **`15/15`** exact *(`deepseek-llm`)* | **1TOK:** Top-5 **5/5 EXACT** `[11, 13, 62, 5427, 403]` (`Δlogp=0.08525`). **RAW:** Top-1 exact (same Top-5 set, `Δlogp=0.01230`, `7/119` prefix after `Paris.\n`). **CHAT:** Top-1 exact (same Top-5 set, `Δlogp=0.00239`, `25/99` prefix, both compute `17 * 23 = 391.`). Verifies Unabsorbed MLA (`attn_kv_b` with `head_dim_k=192 != head_dim_v=128`), YaRN `factor=40` + `yarn_log_multiplier=0.0707` (`kq_scale=0.11472`), softmax unnormalized MoE, and 3-tier cache (`0.98s` load, `VSlots=661`, `RSlots=812` in `arch_deepseek2_parity.json`). | **`11.46 T/s`** (steady **`13.07`**), TTFT `5389 ms`, VRAM `3836 MiB`*, RAM `3598 MiB` |

> *VRAM Telemetry Footnote: In the archived `part3_perf_telemetry.json` run, `gemma2`/`gemma3`/`phi3` reported process-only `cuda.peak_allocated_bytes()`, whereas `qwen35`/`deepseek2` originally reported system-wide `total_vram - free_after` (which includes Windows DWM). Post-audit hardening unified `src/qwen35.rs` and `src/deepseek.rs` onto process-only `cuda.peak_allocated_bytes()` and added live bandwidth accounting (`vram_bytes_read`, `ram_bytes_read`, `nvme_bytes_read`).

---

### 2.3 Safety Guardrails, Adversarial Audit Fixes & Corrupted/Unsupported GGUF Hardening

- **Removed silent architecture fallback:** `src/gguf.rs::arch()` now returns `"unknown"` when `general.architecture` is absent (no longer `"llama"`), and `src/model.rs` explicitly rejects any unknown architecture with the list of supported architectures.
- **Early Vision/Multimodal (`mmproj` / `clip`) detection:** `src/main.rs` checks `general.type == "mmproj"` or `general.architecture == "clip"` *before* dispatching to any architecture loader, cleanly exiting (`rc = 1`) with an actionable diagnostic (`mmproj-F16.gguf` verified).
- **Strict GGUF binary bounds validation (`src/gguf.rs`):** Both `GgufFile::open` and `GgufSplitMeta::open` now guard against `Cursor::read_bytes` integer overflow, pre-check remaining bytes before array `Vec::with_capacity` (preventing OOM aborts), reject `alignment == 0` / non-power-of-two, validate `n_dims in 1..=8`, non-zero dimensions, `ne0 % block_size == 0`, checked byte arithmetic, and `file_offset + nbytes <= file_len`.
- **VRAM, RAM & CUDA Bounds Guardrails:**
  - `src/qwen35.rs`: `>= 220 MiB` free VRAM reserve + automatic CPU-tiered spillover, `Drop` cleanup of all `GpuBuf`/`PinnedBuf`, zero raw-pointer aliasing UB, F16/BF16/F32/MXFP4 GPU `needs_f32_input()` guards, and CPU scratch bounds checks.
  - `src/deepseek.rs`: pre-allocation GPU trunk + KV + scratch VRAM budget check against `>= 260 MiB` OS reserve (and `--vram-mb`), `>= 2.0 GiB` OS RAM reserve via `DirectNvmeReader` + `VramExpertCache`/`RamExpertCache`, heterogeneous VRAM→RAM demotion fixed to use the *evicted* expert's layer byte sizes (`ev_loc`), wave-safe `RamExpertCache::try_alloc_slot_lfu` preventing protected slot-0 clobber under tight `--ram-mb`, F16/BF16/F32/MXFP4 GPU FFN/MoE `down` fallback guards, zero raw-pointer aliasing UB, and full `Drop` cleanup.
  - `src/gpu_ops.rs` & loaders: explicit bounds validation on `head_dim <= 256`, MLA `head_dim_k <= 640` / `head_dim_v <= 512`, and Q8_1 `k >= 32 && k % 32 == 0` before CUDA kernel launches.
  - `src/tokenizer.rs` & `src/main.rs`: safe bounds-checked `<0x..>` byte decoding for `tt == 6`, SentencePiece leading-space escaping fix, empty-prompt guards in `logits`, and un-cached final-token multi-turn fixups for DeepSeek & Qwen3.5.

---

### 2.4 Intentionally Deferred Items (Honest Scope Boundary)

Nothing below is claimed as real-GGUF verified until downloaded and validated end-to-end against `llama.cpp`:

| Deferred Feature / Variant | Current Behavior | Technical Reason for Dedicated Milestone |
| :--- | :--- | :--- |
| **Vision / Multimodal (`mmproj`, CLIP / SigLIP / Qwen-VL / Gemma-3-VL image input)** | Cleanly rejected with clear diagnostic (`mmproj-F16.gguf` verified `rc = 1`). Companion text GGUFs (`Qwen3.5-0.8B`, `Gemma-3`) run text-only cleanly. | Full VL support requires a zero-dependency image decoder (PNG/JPEG/WebP + resize/patchify/normalize), a dedicated ViT/SigLIP/Qwen3VL vision encoder (`v.blk.*`, 2D/M-RoPE patch positions, spatial merger), and multi-modal embedding injection (`input_embeds` splicing + 3D M-RoPE position IDs). Keeping this in its own milestone protects core text/MoE engine stability. |
| **Gemma 4 (`general.architecture = gemma4`)** | Cleanly rejected as unsupported. | Introduces a distinct `gemma4` BPE tokenizer (`514K` merges), Per-Layer Input Embeddings (`per_layer_token_embd`, `per_layer_model_proj`), 20 shared-KV layers, per-layer heterogeneous FFN widths (`6144`/`12288`), and `layer_output_scale`. Deferred until a real Gemma 4 GGUF is implemented and verified end-to-end. |
| **Gemma 3 4B / 12B / 27B real-GGUF run** | Linear RoPE scaling (`factor = 8` on global layers, `1.0` on SWA layers) implemented on GPU & CPU and unit-tested (`cargo test`); **real-GGUF verified only on `gemma-3-1b-it` (`factor = 1.0`)**. | Larger Gemma 3 GGUFs were not downloaded in this pass; keep marked honestly as linear-RoPE unit-tested until a 4B+ GGUF is verified end-to-end. |
| **DeepSeek-V3/R1 `q_lora_rank > 0` (e.g., 236B/671B) & `n_expert_groups > 1` on real GGUF** | Code path implemented in `src/deepseek.rs` and unit-tested (`deepseek_route_topk` group-limited test passes); **not yet verified on a real `q_lora_rank > 0` GGUF**. | Official `deepseek2` GGUFs with `q_lora_rank > 0` (DeepSeek-V2.5 236B, DeepSeek-V3/R1 671B, GLM-4.7-Flash 30B) exceed local free-space/testing budget for this pass; `Moonlight-16B` and `DeepSeek-V2-Lite` both use `q_lora_rank = 0`. Marked honestly as unit-tested rather than real-GGUF verified. |
| **`qwen35moe` (Sparse MoE variant of Qwen3.5), untied `qwen35` & `Qwen3.8-27B` real-GGUF run** | `qwen35` dense architecture is real-GGUF verified on `Qwen3.5-0.8B` (tied head, full GPU + `--cpu-only`). `qwen35moe` is cleanly rejected as unsupported until wired to the 3-tier MoE engine. | Untied `output.weight` and partial hybrid GPU+CPU layer spillover in `src/qwen35.rs` are code-implemented but not yet verified on a multi-GB untied `qwen35` GGUF (such as `Qwen3.8-27B`); `qwen35moe` adds sparse MoE experts on top of `qwen35`. |

---

## 3. Part 1 Summary (Accuracy Audit & V2 Benchmarks — Preserved Reference)

- **Tokenizer & Sampling Fixes (`v0.3.1`):** Exact `llama.cpp` tokenizer parity (`80/80` on existing 4 models + `90/90` on 6 new Part 3 models = **`170/170` exact matches** across 10 real GGUFs), deterministic `BTreeMap` MoE accumulation, `.round_ties_even()` CPU Q8_1 parity with CUDA `__float2int_rn`, non-cumulative `repeat_penalty`.
- **Verifiable Intelligence Suite (`BENCHMARKS_V2.md`):** `ferrous-llm` **`46/48` (95.8%)** (`12/12` live Python coding tests) vs `llama.cpp b13548` **`43/48` (89.6%)** (`12/12` live Python tests).
- **Honest V2 Benchmarks (`BENCHMARKS_V2.md`):** On 6 diverse real prompts (AC power, `ctx=1024`, `temp=0`): `LFM2.5-8B` statistical decode tie (`33.6` vs `31.1–35.3 T/s`, `1.83×` lower RAM), `Qwen3-30B-Q2_K` FerrousLLM wins (`25.4–29.6` vs `20.6–27.3 T/s`), `Qwen3-30B-Q6_K` split (`4.71` vs `4.79` Div-6; FerrousLLM wins cold start `6.61` vs `5.02`, multi-turn `4.57` vs `3.59`, and keeps `1.1–1.5 GiB` OS RAM free vs `0.00 GiB`), `Qwen4-35B-UD-Q6_K` FerrousLLM wins cold (`6.04–6.45` vs `2.61`), Div-6 (`5.23` vs `5.08`), multi-turn (`5.40` vs `4.46`), and native cross-drive `--ple`.

---

## 4. Next Priorities
1. **Optimize Dense I-Quant CUDA Kernels:** Add 2-row / warp-register LUT fast paths for `IQ4_XS` / `IQ3_XXS` / `IQ2_XXS` to lift `gemma-2-2b-IQ4_XS` from `16 T/s` toward `60+ T/s`.
2. **Gemma 4 (`gemma4`) & `qwen35moe` Support:** Implement `gemma4` BPE + PLE + shared-KV layers and `qwen35moe` sparse MoE on the 3-tier engine.
3. **Dedicated Vision / Multimodal (VL) Milestone:** Pure-Rust image loader + CLIP/SigLIP/Qwen3VL `mmproj` encoder + M-RoPE embedding splicing.
4. **Platform verification** — Linux NVIDIA runtime tests, Linux packaging, Windows CI and additional client checks. See the [public roadmap](ROADMAP.md) for hardware backends and server follow-ups.
