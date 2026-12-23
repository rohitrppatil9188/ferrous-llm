#!/usr/bin/env python3
"""Cross-platform parity checker for FerrousLLM vs. llama.cpp (#12).

Zero third-party dependencies (Python 3 stdlib only).
Runs greedy (temp=0) coding, math, and factual prompts against a local GGUF
using `ferrous-llm` and optionally `llama-cli`, computes normalized prefix &
word-overlap parity, and writes standardized JSON + Markdown reports.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "math_arith",
        "prompt": "What is 17 * 23? Answer with just the number.",
    },
    {
        "id": "code_prime",
        "prompt": "Write a concise Python function is_prime(n) that returns True if n is prime.",
    },
    {
        "id": "factual_moe",
        "prompt": "Explain what a Mixture of Experts neural network is in 2 concise sentences.",
    },
]


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def token_overlap_ratio(a: str, b: str) -> float:
    ta = set(re.findall(r"\w+", a.lower()))
    tb = set(re.findall(r"\w+", b.lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta), len(tb))


def run_cmd(cmd: List[str], timeout_s: int) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout_s}s"


def compare_outputs(ferrous_out: str, llama_out: Optional[str]) -> Dict[str, object]:
    nf = normalize_text(ferrous_out)
    if llama_out is None:
        return {
            "status": "skipped",
            "exact_match": None,
            "prefix_chars": None,
            "overlap_ratio": None,
        }
    nl = normalize_text(llama_out)
    exact = nf == nl
    return {
        "status": "pass" if exact or token_overlap_ratio(nf, nl) >= 0.6 else "diff",
        "exact_match": exact,
        "prefix_chars": common_prefix_chars(nf, nl),
        "overlap_ratio": round(token_overlap_ratio(nf, nl), 4),
    }


def write_reports(out_dir: Path, payload: Dict[str, object]) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "parity.json"
    md_path = out_dir / "parity.md"

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# FerrousLLM Parity Report",
        "",
        f"- Timestamp: `{payload['timestamp']}`",
        f"- Model: `{payload['model']}`",
        f"- Max tokens: `{payload['max_tokens']}` | Ctx: `{payload['ctx']}`",
        "",
        "| Prompt ID | Status | Exact | Prefix Chars | Overlap |",
        "|---|---|---|---:|---:|",
    ]
    for r in payload["results"]:  # type: ignore[index]
        cmp = r["comparison"]
        exact = "-" if cmp["exact_match"] is None else str(cmp["exact_match"])
        prefix = "-" if cmp["prefix_chars"] is None else str(cmp["prefix_chars"])
        overlap = "-" if cmp["overlap_ratio"] is None else f"{cmp['overlap_ratio']:.2f}"
        lines.append(f"| `{r['id']}` | {str(cmp['status']).upper()} | {exact} | {prefix} | {overlap} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare ferrous-llm vs llama-cli greedy outputs.")
    p.add_argument("--model", required=True, help="Path to GGUF model file")
    p.add_argument("--ferrous-bin", required=True, help="Path to ferrous-llm executable")
    p.add_argument("--llama-bin", default="", help="Optional path to llama-cli executable")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--out-dir", default="./benchmarks/results")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    model = args.model
    results: List[Dict[str, object]] = []

    for item in DEFAULT_PROMPTS:
        pid = item["id"]
        prompt = item["prompt"]
        f_cmd = [
            args.ferrous_bin,
            "run",
            "--model", model,
            "--prompt", prompt,
            "--max-tokens", str(args.max_tokens),
            "--ctx", str(args.ctx),
            "--temp", "0",
            "--threads", str(args.threads),
        ]
        f_rc, f_out, f_err = run_cmd(f_cmd, args.timeout)

        l_rc: Optional[int] = None
        l_out: Optional[str] = None
        l_err: Optional[str] = None
        if args.llama_bin:
            l_cmd = [
                args.llama_bin,
                "-m", model,
                "-p", prompt,
                "-n", str(args.max_tokens),
                "-c", str(args.ctx),
                "--temp", "0",
                "-t", str(args.threads),
                "--no-display-prompt",
            ]
            l_rc, l_out, l_err = run_cmd(l_cmd, args.timeout)

        comparison = compare_outputs(f_out, l_out if l_rc == 0 else None)
        results.append({
            "id": pid,
            "prompt": prompt,
            "ferrous_rc": f_rc,
            "llama_rc": l_rc,
            "comparison": comparison,
            "ferrous_stderr_tail": f_err[-240:] if f_rc != 0 else "",
            "llama_stderr_tail": (l_err or "")[-240:] if l_rc not in (None, 0) else "",
        })

    payload: Dict[str, object] = {
        "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "max_tokens": args.max_tokens,
        "ctx": args.ctx,
        "threads": args.threads,
        "results": results,
    }
    json_path, md_path = write_reports(Path(args.out_dir), payload)
    print(f"Wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
