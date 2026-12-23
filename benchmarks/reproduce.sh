#!/usr/bin/env bash
# Reproducible cross-platform benchmark script comparing ferrous-llm vs. llama.cpp
# using identical GGUF model files, prompt, context (1024), threads, and greedy sampling.
#
# Usage:
#   ./benchmarks/reproduce.sh [MODELS_DIR] [FERROUS_BIN] [LLAMA_DIR] [THREADS] [CTX]

set -euo pipefail

MODELS_DIR="${1:-./models}"
FERROUS_BIN="${2:-./target/release/ferrous-llm}"
LLAMA_DIR="${3:-}"
THREADS="${4:-$(nproc 2>/dev/null || echo 6)}"
CTX="${5:-1024}"
OUT_DIR="${OUT_DIR:-./benchmarks/results}"

mkdir -p "$OUT_DIR"

PROMPT="Explain what a Mixture of Experts neural network is in 3 concise sentences."
CODE_PROMPT="Write a clean Python function to check if a number is prime, with docstring and example usage."

LFM8B="$MODELS_DIR/LFM2.5-8B-A1B-Q6_K.gguf"
QWEN3_Q2="$MODELS_DIR/Qwen3-30B-A3B-Q2_K.gguf"
QWEN3_Q6="$MODELS_DIR/Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf"
QWEN4_P1="$MODELS_DIR/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf"

SUMMARY_MD="$OUT_DIR/summary.md"
SUMMARY_JSON="$OUT_DIR/summary.json"
TIMESTAMP="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
HOST_INFO="$(uname -srm)"

{
  echo "# FerrousLLM Benchmark Summary"
  echo
  echo "- Timestamp: \`$TIMESTAMP\`"
  echo "- Host: \`$HOST_INFO\`"
  echo "- Threads: \`$THREADS\` | Context: \`$CTX\`"
  echo
  echo "| Model | Mode | Status | Log |"
  echo "|---|---|---|---|"
} > "$SUMMARY_MD"

RESULTS=()

run_bench() {
  local label="$1"
  local mode="$2"
  local log_name="$3"
  shift 3
  local log_path="$OUT_DIR/${log_name}.log"
  echo ">>> [$label] ($mode)"
  if "$@" > "$log_path" 2>&1; then
    echo "| $label | $mode | OK | \`$log_name.log\` |" >> "$SUMMARY_MD"
    RESULTS+=("{\"model\":\"$label\",\"mode\":\"$mode\",\"status\":\"ok\",\"log\":\"$log_name.log\"}")
  else
    echo "| $label | $mode | FAILED | \`$log_name.log\` |" >> "$SUMMARY_MD"
    RESULTS+=("{\"model\":\"$label\",\"mode\":\"$mode\",\"status\":\"failed\",\"log\":\"$log_name.log\"}")
  fi
}

echo "=== 1. ferrous-llm Benchmarks ==="
if [[ -f "$LFM8B" ]]; then
  run_bench "LFM2.5-8B-A1B-Q6_K" "bench" "lfm8b_ferrous" \
    "$FERROUS_BIN" bench --model "$LFM8B" --prompt "$PROMPT" --max-tokens 64 --ctx "$CTX" --ram-mb 4000 --runs 3 --chat --threads "$THREADS"
fi
if [[ -f "$QWEN3_Q2" ]]; then
  run_bench "Qwen3-30B-A3B-Q2_K" "bench" "qwen3_q2_ferrous" \
    "$FERROUS_BIN" bench --model "$QWEN3_Q2" --prompt "$PROMPT" --max-tokens 64 --ctx "$CTX" --ram-mb 0 --runs 2 --chat --threads "$THREADS"
fi
if [[ -f "$QWEN3_Q6" ]]; then
  run_bench "Qwen3-30B-A3B-Q6_K" "bench" "qwen3_q6_ferrous" \
    "$FERROUS_BIN" bench --model "$QWEN3_Q6" --prompt "$PROMPT" --max-tokens 32 --ctx "$CTX" --ram-mb 7000 --runs 2 --chat --threads "$THREADS"
fi
if [[ -f "$QWEN4_P1" ]]; then
  run_bench "Qwen4-35B-A3B-UD-Q6_K" "mtp-k2" "qwen4_k2_ferrous" \
    "$FERROUS_BIN" bench --model "$QWEN4_P1" --prompt "$PROMPT" --max-tokens 64 --ctx "$CTX" --ram-mb 7200 --runs 2 --chat --no-think --spec mtp --spec-k 2 --threads "$THREADS"
  run_bench "Qwen4-35B-A3B-UD-Q6_K" "code-mtp-k3" "qwen4_k3_ferrous" \
    "$FERROUS_BIN" bench --model "$QWEN4_P1" --prompt "$CODE_PROMPT" --max-tokens 80 --ctx "$CTX" --ram-mb 0 --runs 2 --chat --no-think --spec mtp --spec-k 3 --threads "$THREADS"
fi

if [[ -n "$LLAMA_DIR" && -x "$LLAMA_DIR/llama-bench" ]]; then
  echo "=== 2. llama.cpp Benchmarks ==="
  LB="$LLAMA_DIR/llama-bench"
  if [[ -f "$LFM8B" ]]; then
    run_bench "LFM2.5-8B-A1B-Q6_K" "llama-bench" "lfm8b_llama" \
      "$LB" -m "$LFM8B" -fitt 256 -fitc "$CTX" -fa 1 -t "$THREADS" -p 38 -n 64 -r 3
  fi
  if [[ -f "$QWEN3_Q2" ]]; then
    run_bench "Qwen3-30B-A3B-Q2_K" "llama-bench" "qwen3_q2_llama" \
      "$LB" -m "$QWEN3_Q2" -fitt 256 -fitc "$CTX" -fa 1 -t "$THREADS" -p 43 -n 64 -r 3
  fi
  if [[ -f "$QWEN3_Q6" ]]; then
    run_bench "Qwen3-30B-A3B-Q6_K" "llama-bench" "qwen3_q6_llama" \
      "$LB" -m "$QWEN3_Q6" -ngl 99 -ncmoe 44,48 -fa 1 -t "$THREADS" -p 39 -n 32 -r 2
  fi
fi

{
  printf '{\n  "timestamp": "%s",\n  "host": "%s",\n  "threads": %s,\n  "ctx": %s,\n  "results": [' "$TIMESTAMP" "$HOST_INFO" "$THREADS" "$CTX"
  if ((${#RESULTS[@]} > 0)); then
    local_joined="$(IFS=,; echo "${RESULTS[*]}")"
    printf '%s' "$local_joined"
  fi
  printf ']\n}\n'
} > "$SUMMARY_JSON"

echo "Saved summary to $SUMMARY_MD and $SUMMARY_JSON"
