from __future__ import annotations

import json

import httpx

from dsserver.config import Config
from dsserver.thinking import inject_thinking, split_thought, thinking_level_for

from .conftest import Handler, build_app, client_for, read_records, streaming_response

GEMINI_REQUEST = {
    "model": "gemini-3.5-flash-lite",
    "stream": True,
    "messages": [{"role": "user", "content": "What is 17*23?"}],
    "reasoning_effort": "high",
}


def completion_handler(content: str, finish_reason: str = "stop", tool_calls=None, usage=None) -> Handler:
    message: dict[str, object] = {"role": "assistant", "content": content}
    payload = {
        "id": "gemini-1",
        "object": "chat.completion",
        "model": "gemini-3.5-flash-lite",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    if tool_calls is not None:
        message["tool_calls"] = tool_calls

    def handler(request: httpx.Request) -> httpx.Response:
        return streaming_response(200, json.dumps(payload).encode(), {"content-type": "application/json"})

    return handler


def gemini_config(config: Config) -> Config:
    config.gemini_thinking = True
    config.deep_paths = ["/v1beta/openai/chat/completions"]
    return config


def test_thinking_level_mapping():
    assert thinking_level_for("high") == "high"
    assert thinking_level_for("medium") == "medium"
    assert thinking_level_for("low") == "low"
    assert thinking_level_for("minimal") == "low"
    assert thinking_level_for("xhigh", "gemini-4-hydrogen") == "xhigh"
    assert thinking_level_for("xhigh", "gemini-4-helium") == "xhigh"
    assert thinking_level_for("xhigh", "gemini-3-flash") == "high"
    assert thinking_level_for(None) == "medium"


def test_inject_thinking_removes_effort_and_forces_non_streaming():
    payload = {"model": "gemini-3.5-flash-lite", "stream": True, "reasoning_effort": "high"}
    assert inject_thinking(payload) is True
    assert "reasoning_effort" not in payload
    assert payload["stream"] is False
    assert payload["extra_body"]["google"]["thinking_config"] == {
        "include_thoughts": True,
        "thinking_level": "high",
    }


def test_inject_thinking_skips_explicit_none():
    payload = {"stream": True, "reasoning_effort": "none"}
    assert inject_thinking(payload) is False
    assert payload["stream"] is True
    assert "extra_body" not in payload


def test_inject_thinking_skips_missing_effort():
    payload = {"model": "gemini-3.5-flash-lite", "stream": True}
    assert inject_thinking(payload) is False
    assert payload["stream"] is True
    assert "extra_body" not in payload
    assert "reasoning_effort" not in payload


def test_split_thought_handles_content_after_tag():
    reasoning, content = split_thought("<thought>Step one</thought>\n\nThe answer is 391.")
    assert reasoning == "Step one"
    assert content == "\n\nThe answer is 391."


def test_split_thought_handles_multiple_blocks():
    reasoning, content = split_thought("<thought>first</thought>keep<thought>second</thought>")
    assert reasoning == "first\n\nsecond"
    assert content == "keep"


async def test_streaming_request_is_sent_non_streaming_with_thinking_config(config):
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return completion_handler("<thought>Compute</thought>391.")(request)

    app = build_app(gemini_config(config), handler)
    async with client_for(app) as client:
        response = await client.post("/v1beta/openai/chat/completions", json=GEMINI_REQUEST)

    assert response.status_code == 200
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["stream"] is False
    assert body["extra_body"]["google"]["thinking_config"]["include_thoughts"] is True
    assert "reasoning_effort" not in body


async def test_image_parts_survive_the_thinking_rewrite_verbatim(config):
    messages = [
        {"role": "system", "content": "be brief"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            ],
        },
    ]
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return completion_handler("<thought>Look</thought>\n\nA calendar.")(request)

    app = build_app(gemini_config(config), handler)
    request = {**GEMINI_REQUEST, "messages": messages}
    async with client_for(app) as client:
        await client.post("/v1beta/openai/chat/completions", json=request)

    sent = seen["body"]
    assert isinstance(sent, dict)
    assert sent["messages"] == messages

    record = read_records(config)[0]
    assert record["request"]["messages"] == messages


async def test_replayed_sse_contains_reasoning_delta(config):
    app = build_app(gemini_config(config), completion_handler("<thought>Compute 17*23</thought>\n\n391."))
    async with client_for(app) as client:
        response = await client.post("/v1beta/openai/chat/completions", json=GEMINI_REQUEST)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    deltas = []
    for line in response.text.splitlines():
        if line.startswith("data:") and "[DONE]" not in line:
            chunk = json.loads(line[len("data:"):])
            if chunk.get("choices") and chunk["choices"][0].get("delta"):
                deltas.append(chunk["choices"][0]["delta"])
    assert deltas[0]["reasoning_content"] == "Compute 17*23"
    assert any(delta.get("content") == "\n\n391." for delta in deltas)
    assert response.text.rstrip().endswith("data: [DONE]")


async def test_replayed_tool_calls_keep_signatures_and_indices(config):
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "Bash", "arguments": "{}"},
            "extra_content": {"google": {"thought_signature": "sig-1"}},
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "Read", "arguments": "{}"},
            "extra_content": {"google": {"thought_signature": "sig-2"}},
        },
    ]
    app = build_app(
        gemini_config(config),
        completion_handler("<thought>use tools</thought>", "tool_calls", tool_calls),
    )
    async with client_for(app) as client:
        response = await client.post("/v1beta/openai/chat/completions", json=GEMINI_REQUEST)

    assert response.status_code == 200
    deltas = []
    for line in response.text.splitlines():
        if line.startswith("data:") and "[DONE]" not in line:
            chunk = json.loads(line[len("data:"):])
            if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("tool_calls"):
                deltas.extend(chunk["choices"][0]["delta"]["tool_calls"])
    assert [d["index"] for d in deltas] == [0, 1]
    assert [d["extra_content"]["google"]["thought_signature"] for d in deltas] == ["sig-1", "sig-2"]


async def test_replayed_exchange_is_recorded_with_reasoning(config):
    app = build_app(gemini_config(config), completion_handler("<thought>Compute</thought>391."))
    async with client_for(app) as client:
        await client.post("/v1beta/openai/chat/completions", json=GEMINI_REQUEST)

    record = read_records(config)[0]
    assert record["kind"] == "chat"
    assert record["request"]["stream"] is True
    assert record["response"]["message"]["reasoning_content"] == "Compute"
    assert record["response"]["message"]["content"] == "391."


NATIVE_SSE = b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'


def native_handler(seen: dict[str, object]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return streaming_response(200, NATIVE_SSE, {"content-type": "text/event-stream"})
    return handler


async def test_no_replay_when_thinking_disabled(config):
    config.gemini_thinking = False
    seen: dict[str, object] = {}
    app = build_app(config, native_handler(seen))
    async with client_for(app) as client:
        await client.post("/v1beta/openai/chat/completions", json=GEMINI_REQUEST)

    body = seen["body"]
    assert isinstance(body, dict)
    assert body["stream"] is True
    assert "extra_body" not in body


async def test_no_replay_when_effort_absent(config):
    """A default session (no reasoning_effort) stays a native stream.

    Otherwise every Gemini request would be forced non-streaming with a
    medium thinking level, raising latency and downgrading the upstream's
    default strength for clients that never asked for thinking.
    """
    seen: dict[str, object] = {}
    app = build_app(gemini_config(config), native_handler(seen))
    payload = {"model": "gemini-3.5-flash-lite", "stream": True, "messages": [{"role": "user", "content": "Hi"}]}
    async with client_for(app) as client:
        response = await client.post("/v1beta/openai/chat/completions", json=payload)

    assert response.content == NATIVE_SSE
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["stream"] is True
    assert "extra_body" not in body
    assert "reasoning_effort" not in body


async def test_effort_none_keeps_native_stream(config):
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return streaming_response(200, b"data: [DONE]\n\n", {"content-type": "text/event-stream"})

    app = build_app(gemini_config(config), handler)
    payload = {**GEMINI_REQUEST, "reasoning_effort": "none"}
    async with client_for(app) as client:
        await client.post("/v1beta/openai/chat/completions", json=payload)

    body = seen["body"]
    assert isinstance(body, dict)
    assert body["stream"] is True
    assert body["reasoning_effort"] == "none"
