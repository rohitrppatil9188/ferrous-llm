# Adaptive inference

Use an explicit window when starting a single-model server. The example keeps LFM2.5's native reasoning mode.

```sh
ferrous-llm serve --model ./models/LFM2.5-8B-A1B-Q6_K.gguf --ctx-size 32768 --max-queue 1 --adaptive --batch-prefill --api-key local
```

Check `/health` before connecting a client. Match the client's context limit to the server. Large prompts, system instructions, tools, conversation history and the requested output all share this limit. The server rejects an oversized request. Physical memory pressure can still interrupt a request. An interrupted request invalidates reusable history.

## How memory is allocated

With `--adaptive`, LFM2.5-8B-A1B starts with 1,024 positions, or 12 MiB of FP16 keys and values. At 32,768 positions it needs 384 MiB. A 64,000-position configuration still works on supported hardware. Capacity grows between forwards while preserving processed rows, then shrinks on a fresh shorter conversation. It does not reserve the entire requested output at the start.

The owner thread drains outstanding reads and copies, invalidates graphs that embed the old addresses and lends GPU expert chunks to the attention cache. Chunks hold whole experts and usually occupy at most 48 MiB. Each attention buffer stays contiguous. The engine replaces one buffer at a time and allows for temporary space. Larger Qwen3 configurations can place entire attention buffers in mapped host memory. This costs bandwidth. The RAM cache gives up expert pages first. If the new geometry cannot fit, generation fails explicitly.

RAM slots can grow and shrink as free memory changes. On a 16 GiB laptop the server keeps a 1.5 GiB system floor and an additional margin. The server checks GPU headroom separately. The GGUF remains the read-only source for a displaced expert. No cache files are written to the SSD.

With `--batch-prefill`, intermediate blocks on the standard adaptive path skip the unused vocabulary projection. The final block always produces logits. The server can reuse only exact token prefixes. Recurrent state also has to match the prefix. Check `usage.prompt_tokens_details.cached_tokens` for reuse.

### Choosing the prompt width

Start with the default eight tokens per block. For long inputs on the LFM2 and Qwen3 mixture-of-experts servers, try adding `--max-batch 64` to `--adaptive --batch-prefill`. Other server paths retain a maximum of 16. This setting changes the number of input positions processed together. It is independent of the conversation limit and the API output budget.

The server loads each selected expert once per block. For experts used by more than 16 positions, CPU workers split the positions into groups of at most eight. GPU launches handle at most 16 expert jobs at a time. The final vocabulary projection still uses the last input row. An exact recurrent checkpoint near the prompt end limits reprocessing when a client drops the reasoning from a follow-up. The server reduces the width if there are too few RAM slots to protect every selected expert.

A wider block can change placement, generated tokens, time to first visible text and peak temperature. Compare completed answers and tool actions as well as prefill time. Leave room for the reply. A repeatable API check is `python scripts/test_adaptive.py` on an otherwise idle LFM2.5 8B server.

### CPU work and optional temperature control

For a prompt with many positions, several tokens may share an expert. The CPU now divides gate and up rows by how many tokens use each expert. All workers use the same row boundaries and the accumulation order is unchanged. Single-token work retains uniform partitions. On supported AVX-512 VNNI CPUs, the Q2_K, Q3_K and Q6_K paths also reuse groups of four scales and sums packed into the existing 64-byte activation block.

On Windows, add `--thermal-guard` to `serve` to enable cooperative cooling. The server checks the NVIDIA driver's installed `System32\nvidia-smi.exe` at startup. Each generation uses one [continuous temperature query](https://docs.nvidia.com/deploy/nvidia-smi/index.html) at 450 ms intervals. The server uses the hottest reported GPU. It stops the reader after a reply, cancellation or error. A Windows job object ties the reader's lifetime to the server process. There is no idle monitoring service.

The guard needs a complete reading before the first model step. It interrupts guarded work on a missing device, invalid temperature, broken stream or reading that is at least 1.5 seconds old. A monitor failure does not switch a request to unguarded generation. Check the server log and the driver if a client reports a cooling error.

The inference thread pauses between model steps at 81 °C and resumes at 76 °C or lower. A reading at 86 °C or higher, or a cooling interval that exceeds six seconds, interrupts the request. The server clears the interrupted request's reusable history. Check the server log for `[thermal]`. This samples periodically, so temperature can change between checks. It does not control fans, clocks or the hardware's thermal protection. Pauses and sampling count toward request latency. Leave the switch off on other operating systems.

## Experimental switches

Start with the following server options off. The placement and lookahead options require `--adaptive`.

| Switch | Behavior | Fallback |
| --- | --- | --- |
| `--backing` | Keeps up to 48 redundant copies of promoted experts in spare RAM. When a GPU victim has an exact RAM copy, its reverse transfer is unnecessary. Aged access counts and measured CPU and promotion times influence replacement. On partially loaded standard MoE models with less than 55% of expert capacity in RAM and VRAM combined, RAM eviction also discounts older hits and gives more weight to recent decode activity than to broad prompt scans. This score never enters the router. | A missing backup takes the normal transfer path. Shrinking RAM drops duplicates first. |
| `--lookahead` | On a partially resident standard MoE model, counts associations across the last two routed layers. Ranks at most one cold read for the next layer within the shadow router's candidates. The actual router supplies the expert IDs and weights. | Demand reads always remain available. Low precision or insufficient overlap pauses speculative reads. Full residency at startup bypasses learning. |
| `--stable-experts` | Disables promotions even with elastic KV allocation. Use it to isolate the effect of dynamic placement. | Excludes the backing and lookahead policies. Released GPU chunks can still force demand reads. |
| `--spec auto` | On eligible, fully GPU-resident dense LFM2 and Qwen3 models, uses a four-token match in recent text to propose a short continuation. The GPU queues ordinary single-token graphs on one stream, then verifies every result. A rejected block restores recurrent and KV state and regenerates one normal step. | Sampling, MoE models, unsupported architectures, incomplete residency, low memory and small remaining windows use ordinary decoding. A rejection or a measured slowdown stops speculation for the request. |

LFM2.5 8B uses ordinary decoding with `--spec auto`. Batched MoE verification changed complete answers in testing, including with promotions disabled. To evaluate a supported dense model, keep the same flags and vary only `--spec auto`. Verification needs at least 320 MiB of driver-reported free VRAM. It stops at the current physical KV boundary without preallocating unused positions. An ordinary step can extend the cache later. A wrong expert prediction uses an isolated I/O page of at most 32 MiB. Only a confirmed demand can swap that page into an allocated RAM slot.

Batching and moving work between CPU and GPU can change rounding, subsequent tokens and answer length. For repeatability use the default fixed server, omit the adaptive switches and compare identical prompts with a fixed sampling configuration. A larger context budget alone does not guarantee recall.

## Reading measurements

- `[time]` separates queue delay, prompt processing and decode. For the standard adaptive MoE path, `prefill_disk` and `prefill_expert_mib` separate prompt-stage expert reads from reply-stage reads. `prefill_cpu_ms` counts prompt-stage CPU expert work and can overlap GPU execution. Compare wall time as well as tokens per second. An answer may spend most of its time reading the input or generating reasoning before visible text.
- `[experts]` reports backup creation events, skipped reverse copies, prefetch attempts, confirmed hits and blocking wait. Saved bytes are per avoided transfer. Different policies can perform different numbers of promotions, so this is not a net speedup measurement.
- `[verify]` reports proposed and accepted tokens, rejected blocks, verification time and fallback. Zero attempts mean the guard or the matching rule prevented drafting.
- Tool requests can include several full prompts. Compare first visible text, correct tool arguments, the actual tool result and final answer. The client controls permissions and executes any actions.

For repeatable loopback checks, use `python scripts/test_adaptive.py` against an isolated 8B server. The test deliberately closes a live stream after a token, checks the cancellation count, then retries the same prompt and checks for zero reused positions. On a freshly started server, `python scripts/bench_adaptive.py` measures four chat turns and reports response digests and visible recall separately. Restart between configurations. Both scripts use the Python standard library. The historical CLI benchmark used a different window and timing method.

Repeat with `python scripts/bench_adaptive.py --reply-limit 2048` to measure normal replies. A reasoning model can reach the historical limit before the first visible word. Compare `visible_turns`, `facts_visible` and `requests_s` alongside the generation rate. A match on three facts only checks recall on the last turn. The per-turn digests cover reasoning and visible text. The client keeps both in the conversation it sends back.

## Liquid DSpark

```sh
ferrous-llm info --model ./models/LFM2.5-8B-A1B-Q6_K.gguf --draft-model ./models/LFM2.5-8B-A1B-DSpark-Q4_K_M.gguf --ctx-size 32768
```

This read-only check inspects the expected tensor dimensions and target feature indices. It does not validate training provenance or run a draft. The [official sidecar](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-DSpark-GGUF) needs target-layer features, a shared embedding and output projection, a Markov correction and a confidence head. The existing Qwen4 DFlash2 executor uses a different layout. The memory estimate assumes an additional FP16 KV cache for five layers and excludes intermediate buffers. A benchmark requires a dedicated, validated executor.

## Research behind the experiments

[ReFrame](https://arxiv.org/abs/2612.41967) and [PagedAttention](https://arxiv.org/abs/2309.06180) motivate sharing capacity and allocating as needed. Contiguous attention rows here preserve the existing CUDA addressing. [MFlashKV](https://arxiv.org/abs/2612.09588) schedules attention data in advance. [MoE-Infinity](https://arxiv.org/abs/2401.14361) studies trace-guided expert offload. The lightweight local predictor uses existing router outputs and observed IDs. It never drops a required expert.

[DSpark](https://arxiv.org/abs/2607.05147), [DFlash](https://arxiv.org/abs/2602.06036), [EAGLE-3](https://arxiv.org/abs/2503.01840), [LayerSkip](https://arxiv.org/abs/2404.16710) and [multi-token training](https://arxiv.org/abs/2404.19737) have different feature, training and verification requirements. The adaptive server uses a suffix proposal because it requires no extra weights or early exit from the target. Qwen4's existing CLI modes remain separate.
