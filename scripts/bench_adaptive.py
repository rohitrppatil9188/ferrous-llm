"""Measure 4 chat turns on a dedicated loopback server. Python stdlib only.

Use one fresh server per variant. Timing includes the HTTP loopback client.
History stays in memory. No response text or credentials are printed.
"""
import argparse
import hashlib
import http.client
import json
import os
import statistics
import time

PORT = int(os.environ.get("FERROUS_TEST_PORT", "8080"))
KEY = os.environ.get("FERROUS_TEST_KEY", "local")
HEADERS = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
TURNS = (
    "I am building a Rust telemetry collector named Kestrel-7 that listens on UDP port 9142 and batches metrics every 250 milliseconds. Acknowledge these specs in two sentences.",
    "What concurrency risks should I watch out for when flushing those batches to disk?",
    "Give a short Rust struct definition for one metric sample with timestamp, name, and value.",
    "Without me repeating it, what was the exact name of my collector, its UDP port, and its batch interval?",
)


def connect():
    return http.client.HTTPConnection("127.0.0.1", PORT, timeout=100)


def health():
    conn = connect()
    try:
        conn.request("GET", "/health", headers=HEADERS)
        response = conn.getresponse()
        d = json.loads(response.read())
        if response.status != 200 or d["busy"] or d["queue_depth"] or d["status"] != "ok":
            raise RuntimeError("Use a healthy, idle, dedicated server")
        return d
    finally:
        conn.close()


def turn(model, messages, thinking, cap):
    body = dict(model=model, messages=messages, temperature=0, max_tokens=cap,
                enable_thinking=thinking, stream=True, stream_options={"include_usage": True})
    conn = connect()
    times, visible, thought = [], [], []
    usage = first_content = None
    start = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), HEADERS)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Request failed ({response.status})")
        for line in response:
            elapsed = time.perf_counter() - start
            if line.strip() == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError("Stream interrupted")
            if event.get("usage"):
                usage = event["usage"]
            if not event.get("choices"):
                continue
            delta = event["choices"][0].get("delta", {})
            r, v = delta.get("reasoning_content"), delta.get("content")
            if r or v:
                times.append(elapsed)
            if r:
                thought.append(r)
            if v:
                if first_content is None and v.strip():
                    first_content = elapsed
                visible.append(v)
        else:
            raise RuntimeError("Stream closed without [DONE]")
        duration = time.perf_counter() - start
    finally:
        conn.close()
    if not usage or len(times) < 2:
        raise RuntimeError("Insufficient timing data")
    txt = "".join(visible)
    message = ("<think>" + "".join(thought) + ("</think>" if visible else "") if thought else "") + txt
    n = usage["completion_tokens"]
    # Legacy stream comparison excludes the first token and the reasoning marker.
    # Use the server [time] log for native forward-pass timing.
    rate = (n - 1 - int(bool(thought))) / (times[-1] - times[0])
    row = dict(prompt=usage["prompt_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"],
               output=n, first_s=times[0], first_visible_s=first_content, wall_s=duration,
               stream_tps=rate, digest=hashlib.sha256(message.encode()).hexdigest())
    return row, message, txt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reply-limit", type=int,
                         help="Tokens per reply (2 through 2048). Omit for historical limits.")
    args = parser.parse_args()
    if args.reply_limit is not None and not 2 <= args.reply_limit <= 2048:
        parser.error("--reply-limit must be between 2 and 2048")
    state = health()
    model = state["model"]
    thinking = model.startswith("LFM2.5-8B")
    if not thinking and not model.startswith(("Qwen3-30B", "Qwen4-35B")):
        raise SystemExit("No matching chat fixture for this model")
    cap = args.reply_limit or (192 if thinking else (128 if "Q2_K" in model else 96))
    print(json.dumps(dict(model=model, window=state["context_length"], thinking=thinking,
                          cap=cap, free_ram_mib=state["free_ram_mib"], free_vram_mib=state["free_vram_mib"])))
    messages, rows = [], []
    for prompt in TURNS:
        messages.append(dict(role="user", content=prompt))
        health()
        row, message, txt = turn(model, messages, thinking, cap)
        messages.append(dict(role="assistant", content=message))
        rows.append(row)
        print(json.dumps(row), flush=True)
        time.sleep(0.4)
    facts = ("Kestrel-7", "9142", "250")
    print(json.dumps(dict(mean_stream_tps=statistics.mean(row["stream_tps"] for row in rows),
                          requests_s=sum(row["wall_s"] for row in rows),
                          visible_turns=sum(row["first_visible_s"] is not None for row in rows),
                          facts_visible=all(f in txt for f in facts),
                          facts_anywhere=all(f in message for f in facts))))


if __name__ == "__main__":
    main()
