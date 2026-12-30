from __future__ import annotations

import json

import httpx

from dsserver.config import Config, load_config
from dsserver.toolargs import dedupe_tool_call_arguments

from .conftest import build_app, client_for, streaming_response


def _payload(raw_arguments: str) -> dict:
    return {
        "model": "gemini-3.1-flash-lite",
        "messages": [
            {"role": "user", "content": "do it"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "Agent", "arguments": raw_arguments},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ],
    }


def test_duplicate_key_is_removed_keeping_the_last_value():
    payload = _payload('{"description":"first","prompt":"p","description":"last"}')
    assert dedupe_tool_call_arguments(payload) is True
    arguments = payload["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"description": "last", "prompt": "p"}
    assert list(json.loads(arguments)) == ["description", "prompt"]


def test_nested_duplicate_key_is_detected():
    payload = _payload('{"outer":{"x":1,"x":2}}')
    assert dedupe_tool_call_arguments(payload) is True
    arguments = payload["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert arguments == '{"outer":{"x":2}}'


def test_clean_arguments_are_left_byte_for_byte_untouched():
    raw = '{ "prompt" : "keep spacing" }'
    payload = _payload(raw)
    assert dedupe_tool_call_arguments(payload) is False
    assert payload["messages"][1]["tool_calls"][0]["function"]["arguments"] == raw


def test_malformed_arguments_and_missing_fields_are_ignored():
    payload = _payload("not json")
    assert dedupe_tool_call_arguments(payload) is False
    assert dedupe_tool_call_arguments({}) is False
    assert dedupe_tool_call_arguments({"messages": [{"role": "user", "content": "hi"}]}) is False


async def test_bridge_repairs_duplicate_keys_when_enabled(config: Config):
    seen: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return streaming_response(200, b'{"ok": true}')

    config.deep_paths = ["/v1beta/openai/chat/completions"]
    config.dedupe_tool_arguments = True
    app = build_app(config, handler)
    payload = _payload('{"description":"first","description":"last"}')
    async with client_for(app) as client:
        response = await client.post("/v1beta/openai/chat/completions", json=payload)

    assert response.status_code == 200
    sent = json.loads(seen["body"])
    arguments = sent["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert arguments == '{"description":"last"}'


async def test_bridge_leaves_duplicate_keys_alone_by_default(config: Config):
    seen: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return streaming_response(200, b'{"ok": true}')

    config.deep_paths = ["/v1beta/openai/chat/completions"]
    raw = '{"description":"first","description":"last"}'
    app = build_app(config, handler)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=_payload(raw)
        )

    assert response.status_code == 200
    sent = json.loads(seen["body"])
    assert sent["messages"][1]["tool_calls"][0]["function"]["arguments"] == raw


def test_config_reads_dedupe_tool_arguments(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("dedupe_tool_arguments = true\n", encoding="utf-8")
    assert load_config(path).dedupe_tool_arguments is True
    path.write_text("port = 8787\n", encoding="utf-8")
    assert load_config(path).dedupe_tool_arguments is False
