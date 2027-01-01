"""Regression check for an idle LFM2 MoE server with --adaptive --batch-prefill.

Start with --ctx-size 32768 and a dedicated test client. Uses only loopback
and Python's standard library. Run from any directory inside this checkout.
"""
import http.client
import json
import os
from pathlib import Path
import time


def call(path, payload=None, expected=200):
    conn = http.client.HTTPConnection(
        "127.0.0.1", int(os.getenv("FERROUS_TEST_PORT", "8080")), timeout=360
    )
    try:
        headers = {
            "Authorization": "Bearer " + os.getenv("FERROUS_TEST_KEY", "local"),
            "Content-Type": "application/json",
        }
        conn.request("GET" if payload is None else "POST", path,
                     None if payload is None else json.dumps(payload), headers)
        response = conn.getresponse()
        data = json.loads(response.read())
        assert response.status == expected, (response.status, path)
        return data
    finally:
        conn.close()


def check_sampling(model):
    """Check the rendered logits path as well as parameter validation."""
    path = "/v1/completions"
    body = dict(model=model, seed=42, max_tokens=8,
                prompt="I am learning to write in English. The first three words in my journal are")

    def text(**options):
        reply = call(path, dict(body, **options))["choices"][0]["text"]
        assert reply
        return reply

    greedy = text(temperature=0)
    assert text(temperature=2, top_k=1) == greedy
    penalized = text(temperature=0, repetition_penalty=2.0)
    assert text(temperature=0, repeat_penalty=2.0) == penalized
    assert text(temperature=0, repeat_penalty=2.0, repeat_last_n=0) == greedy
    if model == "LFM2.5-8B-A1B-Q6_K":
        assert penalized != greedy, "Repetition penalty did not change the 8B fixture"
    for invalid in [dict(top_k=-1), dict(top_k=1.5), dict(repeat_last_n=-1),
                    dict(repetition_penalty=0), dict(repeat_penalty="bad"),
                    dict(repetition_penalty=2, repeat_penalty=2)]:
        call(path, dict(body, **invalid), 400)
    print("Checked top-k, greedy penalty, disabled history, aliases and rejection")


def check_disconnect(model):
    """Drop a live response and repeat the prompt to catch stale prefix reuse."""
    path = "/v1/chat/completions"
    prompt = "Write out the numbers from one to three hundred in sequence."
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=512, stream=True)
    initial = call("/health")["cancelled"]
    conn = http.client.HTTPConnection(
        "127.0.0.1", int(os.getenv("FERROUS_TEST_PORT", "8080")), timeout=60
    )
    try:
        conn.request("POST", path, json.dumps(body), {
            "Authorization": "Bearer " + os.getenv("FERROUS_TEST_KEY", "local"),
            "Content-Type": "application/json",
        })
        with conn.getresponse() as response:
            assert response.status == 200
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                choices = json.loads(line[6:]).get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        break
            else:
                raise AssertionError("Stream ended before sending a token")
    finally:
        conn.close()
    until = time.monotonic() + 15
    while time.monotonic() < until:
        state = call("/health")
        if not state["busy"] and state["cancelled"] == initial + 1:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("Server did not record the disconnection")
    reply = call(path, dict(body, stream=False, max_tokens=8))
    assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert reply["usage"]["completion_tokens"] > 0
    print("Checked cancellation after a streamed token and a clean retry")


def main():
    before = call("/health")
    assert before["status"] == "ok" and before["context_length"] >= 4096
    assert not before["busy"] and before["queue_depth"] == 0
    check_sampling(before["model"])
    config = dict(model=before["model"], temperature=0, enable_thinking=False)
    chat = "/v1/chat/completions"
    counter = "/v1/messages/count_tokens"

    def user(text):
        return {"role": "user", "content": text}

    # Multiple complete prefill blocks including the last MoE layer.
    history = [user("Answer in one word. Is an apple a fruit?")]
    first = call(chat, dict(**config, messages=history, max_tokens=256))
    assert first["usage"]["prompt_tokens"] > 16
    assert first["choices"][0]["message"]["content"].strip()
    source = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    history = [user("Below is an excerpt. Identify the project by name.\n" + source[:5600])]
    n = call(counter, dict(**config, messages=history))["input_tokens"]
    assert 1024 < n < before["context_length"] - 512, n
    call(chat, dict(**config, messages=history, max_tokens=before["context_length"] + 1 - n), 400)
    result = call(chat, dict(**config, messages=history, max_tokens=256))
    assert result["usage"]["prompt_tokens"] == n
    message = result["choices"][0]["message"]
    assert message["content"].strip()
    history += [dict(role="assistant", content=message["content"]),
                user("Which programming language does it use? Answer in one word.")]
    follow = call(chat, dict(**config, messages=history, max_tokens=256))
    reused = follow["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert reused >= n - 32, (reused, n)
    fresh = call(chat, dict(**config, messages=[user("Name one planet.")], max_tokens=256))
    assert fresh["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert fresh["choices"][0]["message"]["content"].strip()
    # A selected function must reach the same engine via each client API.
    # This fixture only inspects requests. It cannot invoke a tool.
    question = user("Use get_code for the city Paris. Call the tool now.")
    schema = dict(type="object", properties={"city": {"type": "string"}},
                  required=["city"], additionalProperties=False)
    name = "get_code"
    fn = dict(name=name, description="Return a code for one city.")
    chat_fn = dict(type="function", function=dict(**fn, parameters=schema))
    named = dict(type="function", function={"name": name})
    result = call(chat, dict(**config, messages=[question], max_tokens=384,
                             tools=[chat_fn], tool_choice=named))
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    action, = choice["message"]["tool_calls"]
    assert action["function"]["name"] == name
    assert json.loads(action["function"]["arguments"]) == {"city": "Paris"}
    responses = "/v1/responses"
    body = dict(**config, input=[question], max_output_tokens=384, store=False,
                tools=[dict(**fn, type="function", parameters=schema)],
                tool_choice=dict(type="function", name=name))
    call(responses, dict(body, previous_response_id="missing"), 400)
    res = call(responses, body)
    item = res["output"][-1]
    assert item["type"] == "function_call" and item["name"] == name
    assert json.loads(item["arguments"]) == {"city": "Paris"}
    result = dict(type="function_call_output", call_id=item["call_id"],
                  output="The code is RIVER37. Reply only with the code.")
    follow = call(responses, dict(**config, input=[question, item, result],
                                  max_output_tokens=384, store=False))
    assert any("RIVER37" in part.get("text", "")
               for m in follow["output"] if m["type"] == "message"
               for part in m["content"])
    messages = "/v1/messages"
    msg = call(messages, dict(**config, messages=[question], max_tokens=384,
                              tools=[dict(**fn, input_schema=schema)],
                              tool_choice=dict(type="tool", name=name)))
    tool = msg["content"][-1]
    assert msg["stop_reason"] == "tool_use"
    assert tool["name"] == name and tool["input"] == {"city": "Paris"}
    print("Checked Chat Completions, Responses with tool result, and Messages")
    check_disconnect(before["model"])
    assert call("/health")["status"] == "ok"
    print(f"Checked batched prefill, length rejection, growth, {reused} reused tokens and reset")


if __name__ == "__main__":
    start = time.monotonic()
    main()
    print(f"Elapsed {time.monotonic() - start:.1f} s")
