from __future__ import annotations

import httpx

from dsserver.app import _brief_error

from .conftest import build_app, client_for


def test_brief_error_extracts_nested_message():
    raw = b'{"error":{"code":503,"message":"This model is currently experiencing high demand. Please retry.","status":"UNAVAILABLE"}}'
    assert _brief_error(raw) == "This model is currently experiencing high demand. Please retry."


def test_brief_error_extracts_flat_message():
    assert _brief_error(b'{"error":{"message":"quota exceeded"}}') == "quota exceeded"


def test_brief_error_extracts_from_list_body():
    raw = b'[{"error":{"code":503,"message":"high demand","status":"UNAVAILABLE"}}]'
    assert _brief_error(raw) == "high demand"


def test_brief_error_falls_back_to_raw_text():
    assert _brief_error(b"upstream exploded\n") == "upstream exploded"


def _usage_handler(prompt: int, completion: int):
    import json

    def handler(request: httpx.Request) -> httpx.Response:
        body = {
            "model": "deepseek-flash",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        }
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps(body).encode()))

    return handler


async def test_console_prints_token_summary(config, capsys):
    config.smart_zone_tokens = 100000
    app = build_app(config, _usage_handler(74000, 15000))
    async with client_for(app) as client:
        await client.post(
            "/chat/completions", json={"model": "deepseek-flash", "messages": [{"role": "user", "content": "Hi"}]}
        )

    out = capsys.readouterr().out
    assert "prompt=74,000" in out
    assert "completion=15,000" in out
    assert "total=89,000" in out
    assert "ctx=74,000/100k (74%)" in out
    assert "status=200" in out
    assert "finish=stop" in out
    assert "msgs=1" in out
    assert "est=1" in out
    assert "gap=+73,999" in out
    assert "deepseek-flash" in out.replace("\033[36m", "").replace("\033[0m", "")


async def test_console_prints_failure_summary(config, capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            stream=httpx.ByteStream(b'{"error":{"code":429,"message":"quota exceeded"}}'),
        )

    app = build_app(config, handler)
    async with client_for(app) as client:
        await client.post(
            "/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]}
        )

    out = capsys.readouterr().out
    assert "[failure]" in out
    assert "status=429" in out
    assert "source=upstream" in out
    assert "est=1" in out
    assert "quota exceeded" in out


async def test_console_prints_for_streaming(config, capsys):
    from .test_capture_streaming import SSE, STREAM_REQUEST, sse_handler

    app = build_app(config, sse_handler(SSE))
    async with client_for(app) as client:
        await client.post("/chat/completions", json=STREAM_REQUEST)

    out = capsys.readouterr().out
    assert "prompt=5" in out
    assert "total=7" in out


async def test_console_warns_when_context_passes_the_smart_zone(config, capsys):
    config.smart_zone_tokens = 100000
    app = build_app(config, _usage_handler(162000, 100))
    async with client_for(app) as client:
        await client.post(
            "/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]}
        )

    out = capsys.readouterr().out
    assert "[warn] ctx=162,000/100k (162%)" in out
    assert "compact the conversation" in out


async def test_console_is_quiet_below_the_smart_zone(config, capsys):
    config.smart_zone_tokens = 100000
    app = build_app(config, _usage_handler(40000, 100))
    async with client_for(app) as client:
        await client.post(
            "/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]}
        )

    assert "[warn]" not in capsys.readouterr().out
    assert "[warn]" not in capsys.readouterr().out
