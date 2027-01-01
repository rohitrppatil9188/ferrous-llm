---
name: Bug Report
about: Report a crash, wrong output, or unexpected error in FerrousLLM (Windows or Linux)
title: "[Bug]: "
labels: bug
---

## Describe the Bug
A clear and concise description of what happened (and what you expected instead).

## Hardware & Environment
- **OS & Kernel/Version:** (e.g. Windows 11 24H2 x64 / Arch Linux 6.x / Ubuntu 24.04)
- **GPU & VRAM:** (e.g. RTX 3050 4 GB / RTX 4070 8 GB / RTX 5070 12 GB)
- **NVIDIA Driver Version:** (output of `nvidia-smi`)
- **CPU & System RAM:** (e.g. Intel i5-11260H, 16 GB RAM)
- **FerrousLLM Version / Commit:** (e.g. `v0.5.0` prebuilt binary or `git rev-parse --short HEAD`)

## Model & Exact Command Run
Remove keys, private paths and conversation data. For server runs include the client version, endpoint, context size and flags.
- **GGUF File & Source URL:** (e.g. `gemma-3-1b-it-Q4_K_M.gguf` from HuggingFace)
- **Exact Command:**
```bash
ferrous-llm run --model ./models/<model.gguf> ...
```

## Full Terminal Output / Error Log
```text
Paste the startup [load]/[mem]/[moe] lines and sanitized error message here
```
