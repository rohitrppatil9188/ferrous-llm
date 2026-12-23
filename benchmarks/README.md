# Reproducible Benchmarks & Parity Suite (#12)

Run identical GGUF benchmarks on Windows or Linux and emit standardized `summary.md`, `summary.json`, and per-run logs under `benchmarks/results/`.

## Windows (PowerShell)

```powershell
.\benchmarks\reproduce.ps1 `
  -ModelsDir "F:\llm_models" `
  -FerrousExe ".\target\release\ferrous-llm.exe" `
  -LlamaDir "C:\tools\llama.cpp"
```

## Linux / macOS (Bash)

```bash
./benchmarks/reproduce.sh /path/to/models ./target/release/ferrous-llm /path/to/llama.cpp
```

## Greedy Output Parity Check (`ferrous-llm` vs `llama-cli`)

Uses Python 3 stdlib only (zero pip dependencies) and writes `benchmarks/results/parity.md` + `benchmarks/results/parity.json`:

```bash
python3 benchmarks/parity_check.py \
  --model /path/to/model.gguf \
  --ferrous-bin ./target/release/ferrous-llm \
  --llama-bin /path/to/llama-cli
```

## Linux Memory & Swap Headroom Probe (#7)

```bash
./scripts/linux_headroom_probe.sh \
  ./target/release/ferrous-llm bench --model /path/to/model.gguf --max-tokens 64 --ctx 1024
```
