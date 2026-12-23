#!/usr/bin/env bash
# Zero-dependency Linux memory & swap headroom probe for FerrousLLM (#7).
# Samples /proc/meminfo before, during, and after any ferrous-llm command and
# prints a summary table (Markdown + JSON) ready to paste into Issue #7.
#
# Usage:
#   ./scripts/linux_headroom_probe.sh <command> [args...]

set -euo pipefail

if (($# < 1)); then
  echo "Usage: $0 <ferrous-llm command...>" >&2
  exit 2
fi

if [[ ! -r /proc/meminfo ]]; then
  echo "Error: /proc/meminfo not readable (this probe targets Linux)." >&2
  exit 1
fi

read_mem_kb() {
  local key="$1"
  awk -v k="${key}:" '$1 == k { print $2; exit }' /proc/meminfo
}

MEM_TOTAL_KB="$(read_mem_kb MemTotal)"
SWAP_TOTAL_KB="$(read_mem_kb SwapTotal)"
START_AVAIL_KB="$(read_mem_kb MemAvailable)"
START_SWAP_FREE_KB="$(read_mem_kb SwapFree)"

MIN_AVAIL_KB="$START_AVAIL_KB"
MIN_SWAP_FREE_KB="$START_SWAP_FREE_KB"
SAMPLES=0
OUT_DIR="${OUT_DIR:-./benchmarks/results}"
mkdir -p "$OUT_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
PROBE_JSON="$OUT_DIR/linux_headroom_${STAMP}.json"

# Launch target command in background and sample /proc/meminfo every 250ms.
"$@" &
PID=$!

while kill -0 "$PID" 2>/dev/null; do
  CUR_AVAIL="$(read_mem_kb MemAvailable)"
  CUR_SWAP_FREE="$(read_mem_kb SwapFree)"
  if [[ -n "$CUR_AVAIL" ]] && (( CUR_AVAIL < MIN_AVAIL_KB )); then
    MIN_AVAIL_KB="$CUR_AVAIL"
  fi
  if [[ -n "$CUR_SWAP_FREE" ]] && (( CUR_SWAP_FREE < MIN_SWAP_FREE_KB )); then
    MIN_SWAP_FREE_KB="$CUR_SWAP_FREE"
  fi
  SAMPLES=$((SAMPLES + 1))
  sleep 0.25
done

set +e
wait "$PID"
EXIT_CODE=$?
set -e

END_AVAIL_KB="$(read_mem_kb MemAvailable)"
END_SWAP_FREE_KB="$(read_mem_kb SwapFree)"
MAX_SWAP_USED_DELTA_KB=$(( START_SWAP_FREE_KB - MIN_SWAP_FREE_KB ))
if (( MAX_SWAP_USED_DELTA_KB < 0 )); then
  MAX_SWAP_USED_DELTA_KB=0
fi

kb_to_gib() {
  awk -v kb="$1" 'BEGIN { printf "%.2f", kb / 1048576.0 }'
}

echo
echo "### Linux Headroom Probe"
echo
echo "| Metric | Value |"
echo "|---|---|"
echo "| Exit code | \`$EXIT_CODE\` |"
echo "| Samples (250ms) | \`$SAMPLES\` |"
echo "| MemTotal | \`$(kb_to_gib "$MEM_TOTAL_KB") GiB\` |"
echo "| MemAvailable (start / min / end) | \`$(kb_to_gib "$START_AVAIL_KB") / $(kb_to_gib "$MIN_AVAIL_KB") / $(kb_to_gib "$END_AVAIL_KB") GiB\` |"
echo "| SwapTotal | \`$(kb_to_gib "$SWAP_TOTAL_KB") GiB\` |"
echo "| Peak swap delta | \`$(kb_to_gib "$MAX_SWAP_USED_DELTA_KB") GiB\` |"

cat > "$PROBE_JSON" <<EOF
{
  "timestamp_utc": "$STAMP",
  "exit_code": $EXIT_CODE,
  "samples": $SAMPLES,
  "mem_total_kb": $MEM_TOTAL_KB,
  "mem_available_start_kb": $START_AVAIL_KB,
  "mem_available_min_kb": $MIN_AVAIL_KB,
  "mem_available_end_kb": $END_AVAIL_KB,
  "swap_total_kb": $SWAP_TOTAL_KB,
  "swap_free_start_kb": $START_SWAP_FREE_KB,
  "swap_free_min_kb": $MIN_SWAP_FREE_KB,
  "swap_free_end_kb": $END_SWAP_FREE_KB,
  "peak_swap_delta_kb": $MAX_SWAP_USED_DELTA_KB
}
EOF

echo "Saved JSON report to $PROBE_JSON"
exit "$EXIT_CODE"
