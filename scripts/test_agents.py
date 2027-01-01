"""Live agent contract checks against a dedicated local server (LFM2.5).

Requires the official openai and anthropic Python clients for testing only.
No model request leaves loopback. No shell commands, real tools or file edits.
"""
import http.client
import json
import os
from contextlib import closing

from openai import OpenAI
from anthropic import Anthropic

HOST = "127.0.0.1"
PORT = int(os.environ.get("FERROUS_TEST_PORT", "8080"))
BASE = f"http://{HOST}:{PORT}"
KEY = os.environ.get("FERROUS_TEST_KEY", "local")
# Reasoning checkpoints can spend more than 80 tokens before the visible answer.
OUTPUT_LIMIT = int(os.environ.get("FERROUS_TEST_MAX_TOKENS", "80"))
CHAT = "/v1/chat/completions"
MSG = "/v1/messages"
RESP = "/v1/responses"


def request(path, data=None, code=200, headers=None):
    with closing(http.client.HTTPConnection(HOST, PORT, timeout=600)) as conn:
        body = json.dumps(data).encode() if data is not None else None
        conn.request("POST" if body else "GET", path, body,
                     {"Content-Type": "application/json", **(headers if headers is not None else {"Authorization": "Bearer " + KEY})})
        response = conn.getresponse()
        value = json.loads(response.read())
        assert response.status == code, (response.status, value)
        if code != 200:
            assert value["error"]["message"], value
        return value


def main():
    model = request("/v1/models")["data"][0]
    assert model["context_length"] == request("/health")["context_length"]
    name = model["id"]
    print("Model", name, "window", model["context_length"])
    user = {"role": "user", "content": "Call get_code with city Paris. Use the tool."}
    signature = dict(name="get_code", description="Return the current code for a city.")
    schema = dict(type="object", properties={"city": {"type": "string"}}, required=["city"], additionalProperties=False)
    f = dict(type="function", **signature, parameters=schema)
    func = dict(type="function", function=dict(**signature, parameters=schema))
    tool = dict(**signature, input_schema=schema)
    args = dict(model=name, temperature=0, max_tokens=OUTPUT_LIMIT)
    history = dict(messages=[user])
    params = dict(**args, **history)
    result = "The code is RIVER37. Reply with this code."
    # Invalid client shapes should fail early, before occupying the model.
    for path, bad in [
        (CHAT, dict(tools=[func, func])),
        (CHAT, dict(tool_choice="required")),
        (CHAT, dict(tool_choice=dict(type="function", function=dict(name="other")), tools=[func])),
        (CHAT, dict(messages=[user, dict(role="tool", content="unmatched", tool_call_id="x")])),
        (CHAT, dict(messages=[user, dict(role="assistant", content=None, tool_calls=[])])),
        (CHAT, dict(tools=[dict(type="web_search")])),
        (RESP, dict(input="Hello", previous_response_id="missing")),
        (RESP, dict(input="Hello", store=True)),
        (RESP, dict(input=[dict(type="function_call_output", call_id="unknown", output="X")])),
        (RESP, dict(input=[dict(role="user", content=[dict(type="input_image")])])),
        (MSG, dict(messages=[dict(role="user", content=[dict(type="tool_result", tool_use_id="x")])])),
        (MSG, dict(tools=[dict(name="bad tool name", input_schema=schema)])),
        (MSG, dict(messages=[dict(role="user", content=[dict(type="image")])])),
    ]:
        request(path, params | bad, 400)
    for headers in [{}, {"x-api-key": "wrong"}, {"x-api-key": KEY, "Authorization": "Bearer " + KEY}]:
        request(MSG, params, 401, headers)
    print("PASS invalid inputs, orphan calls, auth and unsupported options")

    with OpenAI(base_url=BASE + "/v1", api_key=KEY, timeout=600, max_retries=0) as client:
        compact = [dict(role="system", content="You answer questions."), dict(role="developer", content="Be concise."),
                   dict(role="user", content="What is 30 plus 12?"), dict(role="user", content="Give only the number.")]
        answer = client.chat.completions.create(**args, messages=compact, tools=[], tool_choice="none")
        assert "42" in answer.choices[0].message.content, answer
        print("PASS consecutive compaction messages")
        choice = dict(type="function", function=dict(name="get_code"))
        spec = dict(**params, tools=[func], tool_choice=choice, parallel_tool_calls=False)
        answer = client.chat.completions.create(**spec)
        print("chat", answer.choices[0])
        c = answer.choices[0].message.tool_calls[0]
        assert answer.choices[0].finish_reason == "tool_calls"
        assert c.function.name == "get_code" and json.loads(c.function.arguments) == {"city": "Paris"}
        with client.chat.completions.create(**spec, stream=True, stream_options=dict(include_usage=True)) as stream:
            chunks = list(stream)
        assert chunks[-1].usage.completion_tokens > 0 and chunks[-2].choices[0].finish_reason == "tool_calls"
        calls = [call for event in chunks[:-1] for call in event.choices[0].delta.tool_calls or []]
        assert calls[0].function.name == c.function.name
        assert json.loads("".join(t.function.arguments or "" for t in calls)) == {"city": "Paris"}
        follow = [user, answer.choices[0].message, dict(role="tool", tool_call_id=c.id, content=result)]
        reply = client.chat.completions.create(**args, messages=follow, tools=[])
        assert "RIVER37" in reply.choices[0].message.content, reply
        print("PASS chat tool call, streaming, usage and tool result")
        opts = dict(model=name, input=[user], temperature=0, store=False, max_output_tokens=OUTPUT_LIMIT,
                    tools=[f], tool_choice=dict(type="function", name="get_code"))
        answer = client.responses.create(**opts)
        print("responses", answer.output)
        c = answer.output[-1]
        assert c.type == "function_call" and c.name == "get_code" and json.loads(c.arguments) == {"city": "Paris"}
        with client.responses.stream(**opts) as stream:
            events = list(stream)
            final = stream.get_final_response()
        assert [e.sequence_number for e in events] == list(range(len(events)))
        assert final.output[-1].arguments == c.arguments and final.status == "completed"
        follow = [user, c, dict(type="function_call_output", call_id=c.call_id, output=result)]
        follow_args = dict(model=name, input=follow, temperature=0, store=False, max_output_tokens=OUTPUT_LIMIT)
        reply = client.responses.create(**follow_args)
        assert "RIVER37" in reply.output_text, reply
        with client.responses.stream(**follow_args) as stream:
            text = "".join(e.delta for e in stream if e.type == "response.output_text.delta")
            assert stream.get_final_response().output_text == text == reply.output_text
        print("PASS Responses function, event order, output items and text")
    with Anthropic(base_url=BASE, api_key=KEY, max_retries=0, timeout=600) as client:
        # The newest Messages SDK omits temperature. The server defaults to greedy.
        args = dict(model=name, max_tokens=OUTPUT_LIMIT)
        opts = dict(**args, **history, tools=[tool], tool_choice=dict(type="tool", name="get_code"))
        answer = client.messages.create(**opts)
        print("messages", answer.content)
        c = answer.content[-1]
        assert answer.stop_reason == "tool_use" and c.name == "get_code" and c.input == {"city": "Paris"}
        with client.messages.stream(**opts) as stream:
            final = stream.get_final_message()
        assert final.content[-1].input == c.input and final.stop_reason == "tool_use"
        follow = [user, dict(role="assistant", content=answer.content),
                  dict(role="user", content=[dict(type="tool_result", tool_use_id=c.id, content=result)])]
        count = client.messages.count_tokens(model=name, messages=follow)
        reply = client.messages.create(**args, messages=follow)
        assert count.input_tokens == reply.usage.input_tokens
        assert "RIVER37" in reply.content[0].text, reply
        with client.messages.stream(**args, messages=follow) as stream:
            text = "".join(stream.text_stream)
            assert text == reply.content[0].text
            assert stream.get_final_message().stop_reason == "end_turn"
        print("PASS Anthropic tool use, results, count_tokens and text streaming")


if __name__ == "__main__":
    main()
