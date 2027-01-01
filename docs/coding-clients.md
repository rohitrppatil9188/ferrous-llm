# Local coding clients

FerrousLLM runs one GGUF at a time. The client supplies the conversation and tool descriptions, checks permissions, runs actions and sends the results back. The server only generates text and structured requests. Keep the client in a test folder and use its approval prompts for edits and shell commands.

## Start the server

Build with `cargo build --release`. Choose a context size that fits the model and GPU. For example, with the corresponding LFM2.5 file in `models` run

```sh
./target/release/ferrous-llm serve --model ./models/LFM2.5-8B-A1B-Q6_K.gguf --ctx-size 32768 --max-queue 1 --adaptive --batch-prefill --api-key local
```

Wait for the URL. Read the loaded model ID and context length before configuring the client.

```sh
curl -H "Authorization: Bearer local" http://127.0.0.1:8080/v1/models
```

For a different file use the returned ID everywhere below. Keep the client window at or below `context_length`. Changing a client setting cannot extend the model's trained context. Input, history, tools and the requested output must fit together.

## Memory and timing

The example uses 32,768 positions. For long LFM2 MoE or Qwen3 MoE prompts, compare the default width against an explicit `--max-batch 64` with both adaptive options enabled. Check answer quality before changing an existing profile. See [Adaptive inference](adaptive-inference.md) for experimental memory and verification switches, measurements and fallbacks.

On LFM2.5 8B A1B, `--adaptive --ctx-size 64000` starts at 1,024 positions (12 MiB) and can grow to 64,000 (750 MiB). The server keeps the active rows when it grows. A fresh, shorter conversation can release the extra space. A model with different attention layers can use much more memory per token.

- The GGUF stays on disk. Frequently used experts can move between RAM and the GPU. Cache misses use direct storage reads. The server checks available memory both while idle and between model steps. It keeps a system reserve of 1.5 GiB on a 16 GiB machine and 2 GiB from 24 GiB upward, plus room for requests and buffers. A sudden allocation by another app can still interrupt a request.
- With adaptive Qwen3, a long request can use GPU-accessible pinned RAM for complete FP16 attention buffers that exceed GPU capacity. This can be slow. The advertised window is a limit, not a promise of enough free memory for every request. If headroom runs out, reduce the input or free memory and retry. Errors before streaming use HTTP 503. A stream already in progress can end in an error.
- `--batch-prefill` plus `--adaptive` processes new text in blocks, including follow-ups. Pure attention models can reuse matching prefixes. Recurrent models normally need an exact continuation. Adaptive LFM2 can also restore one saved convolution state if the token prefix matches, including when the client omits reasoning on a tool follow-up. Reuse applies to the last conversation held by this process. Check `usage.prompt_tokens_details.cached_tokens`. Both batching and adaptive placement can change the answer. Omit both flags when comparing deterministic output.
- `[prefill]` tracks progress on long prompts. `[time]` reports queue time, preparation through first-token logits, generation rate and expert counters for the decode phase. The model must read the uncached input before answering. A client can add startup time, tool execution and hidden reasoning before the first visible text. Long requests receive SSE keep-alives. For simple requests try `enable_thinking: false` if supported by the model. Check answer quality before using that setting for coding.
- With this example running in isolation, `python scripts/test_adaptive.py` checks the final prefill layer, context growth, overflow rejection, reuse and recovery. The test uses only loopback and Python's standard library.

## Choose a client

### OpenCode 2

Create `opencode.json` in an empty project. The example gives you a text-only default agent and a second one that asks before using local tools. The command above uses a demonstration key for loopback. Avoid putting real credentials into project files.

```json
{
  "model": "ferrous/LFM2.5-8B-A1B-Q6_K",
  "default_agent": "localchat",
  "providers": {
    "ferrous": {
      "name": "FerrousLLM",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local"},
      "body": {"temperature": 0, "enable_thinking": true},
      "models": {
        "LFM2.5-8B-A1B-Q6_K": {
          "name": "LFM2.5-8B-A1B-Q6_K",
          "capabilities": {"tools": true, "input": ["text"], "output": ["text"]},
          "limit": {"context": 32768, "output": 2048}
        }
      }
    }
  },
  "agents": {
    "localchat": {
      "mode": "primary",
      "description": "Local text chat",
      "system": "Answer the user directly, in plain text. Give just the requested answer. Do not use tools. When given a template for a conversation summary, follow that template exactly.",
      "permissions": [{"action": "*", "resource": "*", "effect": "deny"}]
    },
    "localbuild": {
      "mode": "primary",
      "description": "Local coding with permission prompts",
      "system": "Use the listed tools when needed. Use their exact names and argument names. Wait for a tool result before reporting success. Respond directly based on the result. For a conversation summary, follow the requested template exactly.",
      "permissions": [
        {"action": "*", "resource": "*", "effect": "deny"},
        {"action": "read", "resource": "*", "effect": "ask"},
        {"action": "edit", "resource": "*", "effect": "ask"},
        {"action": "shell", "resource": "*", "effect": "ask"}
      ]
    }
  }
}
```

Start a **new session** in that project. Check both the agent and the selected model. Existing sessions can retain their previous choices. Automatic compaction summarizes older messages when the client estimates that space is low. The system prompt and tool definitions count too. At 2,048 tokens a coding agent can start compacting on its first question. The server accepts the adjacent messages used during compaction. The model must still produce a useful summary in the client's requested format. A smaller model may miss details. A reasoning checkpoint can spend hundreds of tokens before writing its summary. Allow room for both in the output limit.

For the 32K example above, this optional top-level setting postpones summarization until needed. OpenCode 2 can otherwise send a second, large request after a reply to prepare a summary. On a single local worker, that can delay your next turn.

```json
{"compaction": {"auto": true, "background": false, "buffer": 6144}}
```

This leaves 6,144 tokens of headroom in the [OpenCode compaction settings](https://opencode.ai/docs/compaction). Adjust this allowance for larger tool results or reply limits. A summary still takes time when it is due. Check the server log for repeated requests and the client for summary errors. Starting a new conversation avoids summarizing a finished task.

### Hermes

Hermes 0.21.1 enforces a 64,000-token minimum for its custom provider. Use a separate profile with a server that actually reports at least that window. For a text-only check use the following settings in the test profile's `config.yaml`.

```yaml
model:
  default: LFM2.5-8B-A1B-Q6_K
  provider: custom
  base_url: http://127.0.0.1:8080/v1
  api_key: local
  api_mode: chat_completions
  context_length: 64000
platform_toolsets:
  cli: []
auxiliary:
  title_generation:
    enabled: false
```

The automatic title request can require a strict JSON schema. Disable it in this test profile. Hermes' troubleshooting mode skips the profile as well as the local provider configuration. Use the configured custom provider explicitly and verify the server address in the client log.

### Codex

Use a separate Codex profile or `CODEX_HOME` for local experiments. This profile uses HTTP streaming through the Responses endpoint.

```toml
model_provider = "ferrous"
model = "LFM2.5-8B-A1B-Q6_K"
model_context_window = 32768
web_search = "disabled"

[model_providers.ferrous]
name = "FerrousLLM"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
supports_websockets = false
env_key = "FERROUS_LOCAL_KEY"
```

Set `FERROUS_LOCAL_KEY` to the matching local key for that process. Start with a simple text question. The client can warn about unknown model metadata. This server does not implement hosted tools, WebSockets or stored responses.

With the isolated profile selected, a read-only smoke test is `codex exec --ephemeral --sandbox read-only --disable multi_agent "Return only the number that equals 19 plus 23. No explanation, no tools."` Run it from a trusted test repository. Even this short question can include thousands of input tokens from the client. Check the server's prompt count before comparing it to bare chat.

### Claude Code

For an isolated, experimental Messages test set the following environment variables only in the test process. Use the server root as the base URL. Claude Code may warn about a non-Claude model ID. Anthropic does not certify third-party models for Claude Code. Avoid sending account credentials to a local proxy.

```text
ANTHROPIC_BASE_URL=http://127.0.0.1:8080
ANTHROPIC_API_KEY=local
ANTHROPIC_MODEL=LFM2.5-8B-A1B-Q6_K
CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768
CLAUDE_CODE_MAX_OUTPUT_TOKENS=512
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
```

## Supported requests

### Sampling

All four generation endpoints accept the following optional local extensions alongside `temperature`, `top_p` and `seed`. These options apply to token selection. They have no effect on which experts run for an input token.

| Parameter | Default | Behavior |
| --- | ---: | --- |
| `top_k` | 0 | Keep up to this many candidate tokens before applying top-p. Zero uses the whole vocabulary. |
| `repetition_penalty` | 1 | Apply a finite penalty of at least 1 once per distinct recent token. The alias `repeat_penalty` is accepted. Supplying both is an error. |
| `repeat_last_n` | 64 | Number of previous tokens to consider, including the rendered prompt. Zero disables the penalty. |

With a penalty, the server applies it before selection even at zero temperature. This requires the full scores and can cost more than the GPU-only maximum. Clients can send the [LFM2.5 8B recommended settings](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B) using `{"temperature":0.2,"top_k":80,"repetition_penalty":1.05}`. These are optional. For comparisons keep the same settings, record the seed and distinguish empty replies from completed answers.

### Routes

| Endpoint | Supported subset |
| --- | --- |
| `POST /v1/chat/completions` | Text messages, developer instructions, function definitions, assistant tool calls and matching tool results. Plain completions also support separate reasoning text. |
| `POST /v1/responses` | Send a string or input items, optional instructions, function definitions and function outputs. Use `store: false` and resend prior history. Streamed responses include full final items. |
| `POST /v1/messages` | Text and system blocks, custom tools, tool use and results, named streaming events. Use `x-api-key` or a bearer token. |
| `POST /v1/messages/count_tokens` | Count the same rendered input used by Messages, including template and tool overhead. |
| `POST /v1/completions` | Raw text continuation. |

If a client sends a final tool result to LFM2 MoE with no system message, no new user text and no remaining tools, the server supplies a default instruction to answer from the returned data. Explicit system instructions take precedence.

The function adapters use the native LFM2 list format and Qwen2/Qwen3 JSON tags. Do not assume that every checkpoint trained on those architectures has learned tool use. A client may request automatic, disabled, required or named calls. The server checks names, object arguments, required fields and common schema constraints. Strict JSON output formats, complete JSON Schema enforcement, hosted tools, images, stored conversations, encrypted reasoning and vendor-specific background services are outside this subset. Validate arguments and permissions in the client. A truncated or malformed function must never be treated as permission to execute anything.

## Reproduce the checks

Use a dedicated instance on loopback with `--max-queue 1 --api-key local`. The Rust executable has no external crate dependencies. For integration tests only, use a separate Python environment with the official OpenAI and Anthropic clients.

```sh
cargo test
cargo test --release
python scripts/test_serve.py
python scripts/test_agents.py
```

Run the Rust suites with the GPU free. Start the server before the Python checks. For reasoning models like LFM2.5 8B A1B, set `FERROUS_TEST_MAX_TOKENS=512` in the client environment for the agent checks. The short default of 80 is for the 1.2B Instruct checkpoint. The first script exercises ordinary completions, queue saturation and cancellation. The second checks the model's answers as well as protocol behavior. It passes a fictional city-code result back to the model and verifies the reply. Generated text and argument accuracy depend on the checkpoint. The separate Rust socket tests use controlled token fragments to test framing, truncated calls and invalid inputs independently of model quality.
