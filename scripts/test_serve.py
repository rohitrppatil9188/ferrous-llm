"""End-to-end checks against a dedicated, already-running local FerrousLLM.
Run with Python 3.10+ and the official openai package. Requires --max-queue 1.
Only the test client needs Python. No engine dependency or external endpoint.
"""
import http.client
import json
import os
import socket
import time
from contextlib import closing
from openai import OpenAI

HOST = "127.0.0.1"
PORT = int(os.environ.get("FERROUS_TEST_PORT", "8080"))
KEY = os.environ.get("FERROUS_TEST_KEY", "local")
BASE = f"http://{HOST}:{PORT}/v1"
CHAT = "/v1/chat/completions"
RAW = "/v1/completions"


def request(method, path, body=None, expected=200, key=KEY):
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    if isinstance(body, dict):
        body = json.dumps(body, ensure_ascii=False).encode()
    with closing(http.client.HTTPConnection(HOST, PORT, timeout=120)) as conn:
        conn.request(method, path, body, headers)
        resp = conn.getresponse()
        raw = resp.read()
        assert resp.status == expected, (path, expected, resp.status, raw[:180])
        assert resp.getheader("Access-Control-Allow-Origin") == "*"
        if expected == 429:
            assert resp.getheader("Retry-After") == "1"
        if method == "HEAD" or expected == 204:
            assert not raw
            return
        if resp.getheader("Content-Type").startswith("text/event-stream"):
            assert raw.endswith(b"data: [DONE]\n\n")
            events = [e for e in raw.decode().split("\n\n") if e != ": keep-alive"]
            assert all(s.startswith("data: ") for s in events[:-1])
            return [json.loads(s[6:]) for s in events[:-2]]
        data = json.loads(raw)
        if expected >= 400:
            assert data["error"]["message"]
        return data


def health():
    h = request("GET", "/health")
    assert h["status"] == "ok" and h["free_ram_mib"] >= 1536 and h["free_vram_mib"] >= 220
    return h


def wait_for(predicate):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        if predicate(health()):
            return
        time.sleep(.025)
    raise AssertionError(health())


def open_job(body):
    s = socket.create_connection((HOST, PORT), timeout=60)
    data = json.dumps(body).encode()
    s.sendall((f"POST {RAW} HTTP/1.1\r\nHost: {HOST}\r\nAuthorization: Bearer {KEY}\r\n"
               f"Content-Length: {len(data)}\r\nContent-Type: application/json\r\n\r\n").encode() + data)
    return s


def queue_checks():
    before = health()
    assert before["max_queue"] == 1
    with socket.create_connection((HOST, PORT), timeout=3) as idle:
        idle.sendall(b"GET /health HTTP/1.1\r\n")
        health()
        with open_job(dict(prompt="Write the numbers from 1 to 500, one number per line.\n1\n2\n3\n",
                           temperature=0, max_tokens=512, stream=True)) as active:
            received = b""
            while b"data: " not in received:
                piece = active.recv(4096)
                assert piece
                received += piece
            with open_job(dict(prompt="The sun rises in the", max_tokens=2)) as waiting:
                wait_for(lambda h: h["busy"] and h["queue_depth"] == 1)
                request("POST", RAW, dict(prompt="Third request"), 429)
            wait_for(lambda h: h["busy"] and h["queue_depth"] == 0)
        wait_for(lambda h: not h["busy"] and h["cancelled"] > before["cancelled"])
    request("POST", RAW, dict(prompt="The nearest star is", max_tokens=1))
    print("PASS idle reader, FIFO admission, 429, queued drop, active cancellation and recovery")


def main():
    print("Initial", health())
    request("OPTIONS", CHAT, expected=204, key="")
    request("HEAD", "/health")
    request("GET", "/missing", expected=404)
    request("POST", RAW, {"model": "missing", "prompt": "Hi"}, 404)
    # A large valid UTF-8 request crosses socket read boundaries.
    request("POST", RAW, {"prompt": "Hello", "metadata": {"note": "π🌍" * 3000}, "max_tokens": 1})
    for bad in [b"{", b"\xff", b'{"messages":[],"messages":[]}', {}, {"messages": []},
                {"messages": [{"role": "user", "content": "abc"}], "max_tokens": 999999}]:
        request("POST", CHAT, bad, 400)
    request("POST", RAW, {"prompt": "a" * 10000}, 400)
    print("PASS HTTP, CORS, HEAD, JSON errors, model and tokenizer limits")
    with OpenAI(base_url=BASE, api_key=KEY, max_retries=0, timeout=120) as client:
        model = client.models.list().data[0].id
        assert model == health()["model"]
        params = dict(model=model, temperature=0, seed=42, top_p=1.0,
                      extra_body={"enable_thinking": False})
        history = [{"role": "system", "content": "Answer briefly."},
                   {"role": "user", "content": "What is the capital of France?"}]
        first = client.chat.completions.create(**params, messages=history, max_completion_tokens=48)
        answer = first.choices[0].message.content
        assert answer and first.usage.completion_tokens > 0
        history += [{"role": "assistant", "content": answer},
                    {"role": "user", "content": "Which river flows through that city?"}]
        second = client.chat.completions.create(**params, messages=history, max_tokens=40)
        reused = second.usage.prompt_tokens_details.cached_tokens
        assert reused > 0, second.usage
        # A raw request invalidates chat state and forces full re-prefill.
        raw = dict(model=model, prompt="The capital of Japan is", temperature=0, max_tokens=12, seed=1)
        baseline = client.completions.create(**raw)
        text = baseline.choices[0].text
        assert len(text) >= 2
        cold = client.chat.completions.create(**params, messages=history, max_tokens=40)
        assert cold.usage.prompt_tokens_details.cached_tokens == 0
        expected = cold.choices[0].message.content
        assert expected and expected == second.choices[0].message.content, "cached vs fresh mismatch"
        assert second.usage.prompt_tokens == cold.usage.prompt_tokens
        print("PASS official SDK multi-turn, cached and fresh outputs identical.",
              "Cached", reused, "of", cold.usage.prompt_tokens, "tokens")
        with client.chat.completions.create(**params, messages=history, max_tokens=40, stream=True,
                                            stream_options={"include_usage": True}) as stream:
            chunks = list(stream)
        assert chunks[0].choices[0].delta.role == "assistant"
        assert chunks[-1].usage.total_tokens == cold.usage.total_tokens
        assert chunks[-2].choices[0].finish_reason in ("length", "stop")
        assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == expected
        print("PASS SDK chat stream, role, final reason, usage and text match", len(chunks), "chunks")
        with client.completions.create(**raw, stream=True) as stream:
            assert "".join(c.choices[0].text for c in stream) == text
        stop = text[1:min(len(text), 8)]
        for value in [stop, ["unlikely marker", stop]]:
            stopped = request("POST", RAW, dict(**raw, stop=value))["choices"][0]
            assert stopped["text"] == text.split(stop)[0] and stopped["finish_reason"] == "stop"
            events = request("POST", RAW, dict(**raw, stop=value, stream=True))
            assert "".join(e["choices"][0]["text"] for e in events) == stopped["text"]
            assert events[-1]["choices"][0]["finish_reason"] == "stop"
        sample = dict(raw, temperature=.65, top_p=.81, seed=123)
        assert client.completions.create(**sample).choices[0].text == client.completions.create(**sample).choices[0].text
        print("PASS raw SSE, split-stop suppression and seeded sampling")
        thought = dict(model=model, messages=history[:2], temperature=0, max_tokens=24, enable_thinking=True)
        message = request("POST", CHAT, thought)["choices"][0]["message"]
        if os.getenv("FERROUS_EXPECT_REASONING") == "1":
            assert message.get("reasoning_content"), "Expected separate reasoning on this model"
        events = request("POST", CHAT, dict(**thought, stream=True))
        for k in ["reasoning_content", "content"]:
            pieces = [e["choices"][0]["delta"].get(k, "") for e in events]
            assert "".join(pieces) == message.get(k, "")
        assert "<think>" not in message["content"] and "</think>" not in message["content"]
        print("PASS chat SSE, thinking enabled, reasoning bytes", len(message.get("reasoning_content", "").encode()))
    queue_checks()
    print("Final", health())


if __name__ == "__main__":
    main()
