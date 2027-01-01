---
name: Hardware Benchmark Report
about: Share verified FerrousLLM speed & RAM headroom results from your Windows or Linux GPU
title: "[Benchmark]: <OS> / <GPU Model> — <Model Name>"
labels: hardware-benchmark
---

## Hardware & OS Specs
- **OS:** (e.g. Windows 11 24H2 x64 / Arch Linux / Ubuntu 24.04)
- **GPU & VRAM:** (e.g. RTX 3050 4 GB / RTX 4070 Laptop 8 GB / RTX 5080 16 GB)
- **NVIDIA Driver Version:** (from `nvidia-smi`)
- **CPU & Threads Used:** (e.g. Ryzen 7 7840HS, `--threads 8`)
- **System RAM:** (e.g. 16 GB / 32 GB DDR5)
- **Storage & Filesystem:** (e.g. PCIe Gen4 NVMe SSD, NTFS / ext4 / btrfs)
- **FerrousLLM Build:** (`v0.5.0` prebuilt `sm_75` or built locally with `FERROUS_CUDA_ARCH=...`)

## Model & Exact Command Run
Remove keys, private paths and conversation data. For server runs include the client version, endpoint, context size and flags.
- **GGUF Model & Quantization:** (e.g. `Qwen3-30B-A3B-Q6_K.gguf` or `Moonlight-16B-A3B.Q2_K.gguf`)
- **Command:**
```bash
ferrous-llm bench --model ./models/<model.gguf> --max-tokens 64 --ctx 1024 --runs 3 --chat --threads 6
```
*(For multi-topic benchmarks without prompt-cache inflation, include `--prompts-file <file.txt>`!)*

## Raw `FERROUS-LLM TELEMETRY` Output
```text
Paste the sanitized [load], [mem], [moe], [bench run], and FERROUS-LLM TELEMETRY block here
```
