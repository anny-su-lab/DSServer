from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from dsserver import app as app_module
from dsserver.app import create_app
from dsserver.config import Config
from dsserver.pool import Cooldown, ModelPool
from dsserver.ratelimit import RateLimit, RateLimiter

from .conftest import Handler, client_for, read_records, streaming_response


def make_config(tmp_path: Any) -> Config:
    return Config(
        upstream_base_url="https://upstream.test",
        store_dir=tmp_path / "data",
        deep_paths=["/v1beta/openai/chat/completions"],
        gemini_thinking=False,
        pools={
            "gemini-3-flash": ModelPool(
                name="gemini-3-flash",
                members=("gemini-3.6-flash", "gemini-3.8-flash"),
                family="3",
                tier="flash",
            )
        },
        rate_limits={
            "gemini-3.6-flash": RateLimit(rpm=4, tpm=230000),
            "gemini-3.8-flash": RateLimit(rpm=4, tpm=230000),
        },
    )


class FixedCounter:
    def __init__(self, value: int) -> None:
        self.value = value

    def count(self, text: str) -> int:
        return self.value


def ok_response(request: httpx.Request) -> httpx.Response:
    payload = {
        "id": "x",
        "object": "chat.completion",
        "model": "whatever",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }
    return streaming_response(200, json.dumps(payload).encode())


def make_app(
    config: Config,
    handler: Handler,
    counter: FixedCounter | None = None,
    limiter: RateLimiter | None = None,
    cooldown: Cooldown | None = None,
) -> FastAPI:
    return create_app(
        config,
        upstream_transport=httpx.MockTransport(handler),
        token_counter=counter or FixedCounter(2),
        rate_limiter=limiter,
        cooldown=cooldown,
    )


def chat_body(model: str) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.asyncio
async def test_pool_request_forwards_resolved_model_and_records_both(tmp_path):
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return ok_response(request)

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )
    assert response.status_code == 200
    assert len(seen) == 1
    assert seen[0]["model"] in {"gemini-3.6-flash", "gemini-3.8-flash"}
    records = read_records(config)
    chat = [r for r in records if r["kind"] == "chat"]
    assert len(chat) == 1
    assert chat[0]["request"]["model"] == "pool:gemini-3-flash"
    assert chat[0]["meta"]["resolved_model"] in {"gemini-3.6-flash", "gemini-3.8-flash"}
    assert chat[0]["meta"]["requested_model"] == "pool:gemini-3-flash"


@pytest.mark.asyncio
async def test_real_model_is_transparent_and_sticky(tmp_path):
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return ok_response(request)

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        for _ in range(2):
            response = await client.post(
                "/v1beta/openai/chat/completions", json=chat_body("gemini-3.6-flash")
            )
            assert response.status_code == 200
    assert all(body["model"] == "gemini-3.6-flash" for body in seen)
    chat = [r for r in read_records(config) if r["kind"] == "chat"]
    assert all("resolved_model" not in r["meta"] for r in chat)


@pytest.mark.asyncio
async def test_unknown_pool_is_rejected_locally(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not reach upstream")

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:does-not-exist")
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unknown_pool"


@pytest.mark.asyncio
async def test_routing_prefers_member_with_headroom(tmp_path):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["model"])
        return ok_response(request)

    config = make_config(tmp_path)
    limiter = RateLimiter(
        {
            "gemini-3.6-flash": RateLimit(rpm=4, tpm=230000),
            "gemini-3.8-flash": RateLimit(rpm=4, tpm=230000),
        },
        clock=lambda: 0.0,
    )
    # Consume most of 3.6's TPM so 3.8 has more headroom; with equal RPD the
    # selector should pick 3.8 without ever troubling the Client.
    limiter.admit("gemini-3.6-flash", 200000)
    app = make_app(config, handler, limiter=limiter)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )
    assert response.status_code == 200
    assert seen == ["gemini-3.8-flash"]


@pytest.mark.asyncio
async def test_all_members_blocked_returns_pool_level_429(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not reach upstream")

    config = make_config(tmp_path)
    limiter = RateLimiter(
        {
            "gemini-3.6-flash": RateLimit(rpm=4, tpm=230000),
            "gemini-3.8-flash": RateLimit(rpm=4, tpm=230000),
        },
        clock=lambda: 0.0,
    )
    # An estimate larger than every member's remaining TPM (but still under
    # each member's ceiling): each member is tried once, all are rejected
    # locally, and the Client gets one pool-level 429 with both attempts
    # recorded. A retryable wall, not a permanent one.
    limiter.admit("gemini-3.6-flash", 100000)
    limiter.admit("gemini-3.8-flash", 100000)
    app = make_app(config, handler, counter=FixedCounter(100000), limiter=limiter)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) >= 1
    failures = [r for r in read_records(config) if r["kind"] == "failure"]
    assert len(failures) == 1
    assert len(failures[0]["meta"]["pool_attempts"]) == 2


@pytest.mark.asyncio
async def test_oversized_request_is_refused_as_too_large_not_429(tmp_path, capsys):
    """A prompt above the ceiling fits no window, so waiting is a lie.

    Regression for 2026-12-04: a 242k-token conversation hit the 230k TPM
    ceiling on every member, each refusal reporting retry_after=1, and the
    Client retried forever while the log filled with `dim=tpm | retry_after=1s`.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not reach upstream")

    config = make_config(tmp_path)
    limiter = RateLimiter(
        {
            "gemini-3.6-flash": RateLimit(rpm=4, tpm=230000),
            "gemini-3.8-flash": RateLimit(rpm=4, tpm=230000),
        },
        clock=lambda: 0.0,
    )
    app = make_app(config, handler, counter=FixedCounter(150000), limiter=limiter)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )

    assert response.status_code == 413
    assert "retry-after" not in response.headers
    error = response.json()["error"]
    assert error["code"] == "prompt_too_large"
    assert error["ceiling_tokens"] == 230000
    assert "compact the conversation" in error["message"]
    failure = next(r for r in read_records(config) if r["kind"] == "failure")
    assert failure["response"]["status"] == 413
    assert all(a["permanent"] for a in failure["meta"]["pool_attempts"])
    assert "[too-large]" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_pool_429_waits_for_the_earliest_member_and_names_them(tmp_path, capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not reach upstream")

    now = [0.0]
    config = make_config(tmp_path)
    limiter = RateLimiter(
        {
            "gemini-3.6-flash": RateLimit(rpm=4, tpm=230000),
            "gemini-3.8-flash": RateLimit(rpm=4, tpm=230000),
        },
        clock=lambda: now[0],
    )
    # Two walls that clear at different times: 3.6 frees up 20s from now
    # (event at t=0), 3.8 frees up 60s from now (event at t=40). A retry after
    # the shorter wait already finds 3.6 open, so the shorter one is correct.
    limiter.admit("gemini-3.6-flash", 50000)
    now[0] = 40.0
    limiter.admit("gemini-3.8-flash", 50000)

    app = make_app(config, handler, counter=FixedCounter(100000), limiter=limiter)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )
    assert response.status_code == 429
    assert response.headers["retry-after"] == "20"
    failure = [r for r in read_records(config) if r["kind"] == "failure"][0]
    assert failure["meta"]["retry_after"] == 20
    waits = sorted(a["retry_after"] for a in failure["meta"]["pool_attempts"])
    assert waits == [20, 60]

    out = capsys.readouterr().out
    assert "blocked=gemini-3.6-flash:tpm/20s,gemini-3.8-flash:tpm/60s" in out


@pytest.mark.asyncio
async def test_upstream_429_is_passed_through_without_retry(tmp_path):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        payload = {"error": {"message": "quota exceeded", "type": "rate_limit_error"}}
        return streaming_response(429, json.dumps(payload).encode())

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )
    assert response.status_code == 429
    assert len(calls) == 1, "Bridge must not retry an upstream 429"
    failures = [r for r in read_records(config) if r["kind"] == "failure"]
    assert failures[0]["response"]["source"] == "upstream"
    assert failures[0]["meta"]["requested_model"] == "pool:gemini-3-flash"


def _limiter_favouring_38() -> RateLimiter:
    """3.8 is the freest member, so it is picked first — the failure case."""
    limiter = RateLimiter(
        {
            "gemini-3.6-flash": RateLimit(rpm=4, tpm=230000),
            "gemini-3.8-flash": RateLimit(rpm=4, tpm=230000),
        },
        clock=lambda: 0.0,
    )
    limiter.admit("gemini-3.6-flash", 200000)
    return limiter


@pytest.mark.asyncio
async def test_upstream_503_cools_the_member_for_the_next_request(tmp_path, capsys):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "gemini-3.8-flash":
            payload = {"error": {"message": "currently experiencing high demand"}}
            return streaming_response(503, json.dumps(payload).encode())
        return ok_response(request)

    config = make_config(tmp_path)
    cooling = Cooldown(60, clock=lambda: 0.0)
    app = make_app(config, handler, limiter=_limiter_favouring_38(), cooldown=cooling)
    async with client_for(app) as client:
        first = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )
        second = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )

    assert first.status_code == 503
    assert second.status_code == 200
    assert calls == ["gemini-3.8-flash", "gemini-3.6-flash"], (
        "a cooled member must not be handed the next request while a sibling is fresh"
    )
    # [cool] now carries an HH:MM:SS timestamp; match the stable tail.
    assert "gemini-3.8-flash | status=503 | 60s" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_transport_error_answers_502_and_records_a_failure(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("Server disconnected")

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )

    # A broken connection must answer, not escape as an unhandled 500.
    assert response.status_code == 502
    error = response.json()["error"]
    assert isinstance(error["message"], str) and error["message"]
    assert isinstance(error["type"], str) and error["type"]
    assert error["code"] == "RemoteProtocolError"

    failures = [r for r in read_records(config) if r["kind"] == "failure"]
    assert len(failures) == 1
    assert failures[0]["response"]["status"] == 502
    assert failures[0]["response"]["source"] == "upstream"
    assert "RemoteProtocolError" in failures[0]["response"]["body"]
    assert "Server disconnected" in failures[0]["response"]["body"]
    # No HTTP response landed, so Google cannot charge RPD for it (ADR 0011).
    assert failures[0]["meta"]["transport_error"] is True


@pytest.mark.asyncio
async def test_transport_error_cools_the_member_for_the_next_request(tmp_path, capsys):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "gemini-3.8-flash":
            raise httpx.RemoteProtocolError("Server disconnected without sending a response")
        return ok_response(request)

    config = make_config(tmp_path)
    cooling = Cooldown(60, clock=lambda: 0.0)
    app = make_app(config, handler, limiter=_limiter_favouring_38(), cooldown=cooling)
    async with client_for(app) as client:
        first = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )
        second = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )

    assert first.status_code == 502
    assert second.status_code == 200
    assert calls == ["gemini-3.8-flash", "gemini-3.6-flash"], (
        "a transport failure is a model health signal; the next request must drift"
    )
    # [cool] now carries an HH:MM:SS timestamp; match the stable tail.
    assert "gemini-3.8-flash | status=502 | 60s" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_upstream_timeout_answers_504(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Upstream did not answer in time")

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
        )

    assert response.status_code == 504
    assert response.json()["error"]["code"] == "ReadTimeout"
    failures = [r for r in read_records(config) if r["kind"] == "failure"]
    assert len(failures) == 1
    assert failures[0]["response"]["status"] == 504
    assert failures[0]["response"]["source"] == "upstream"


@pytest.mark.asyncio
async def test_upstream_400_cools_nothing(tmp_path):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "gemini-3.8-flash":
            payload = {"error": {"message": "invalid request"}}
            return streaming_response(400, json.dumps(payload).encode())
        return ok_response(request)

    config = make_config(tmp_path)
    cooling = Cooldown(60, clock=lambda: 0.0)
    app = make_app(config, handler, limiter=_limiter_favouring_38(), cooldown=cooling)
    async with client_for(app) as client:
        for _ in range(2):
            response = await client.post(
                "/v1beta/openai/chat/completions", json=chat_body("pool:gemini-3-flash")
            )
            assert response.status_code == 400

    assert calls == ["gemini-3.8-flash", "gemini-3.8-flash"], (
        "a bad request is not a model fault; it must not punish a sibling"
    )


@pytest.mark.asyncio
async def test_heartbeat_ends_cleanly_when_send_raises(tmp_path, capsys, monkeypatch):
    """The heartbeat must tick during the wait and stop the moment send fails."""

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.05)
        raise httpx.RemoteProtocolError("Server disconnected")

    monkeypatch.setattr(app_module, "HEARTBEAT_INTERVAL", 0.01)
    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=chat_body("gemini-3.6-flash")
        )
    assert response.status_code == 502

    out = capsys.readouterr().out
    waits = [line for line in out.splitlines() if "[wait]" in line]
    assert waits, out
    # Every heartbeat line is whole: one prefix, one counter, no interleaving.
    assert all(
        re.fullmatch(r"\[wait\] .+ \| upstream pending \| \d+s", line) for line in waits
    ), waits
    assert "Traceback" not in out

    await asyncio.sleep(0.05)
    # The cancelled pulse must not keep printing once the request is answered.
    assert "[wait]" not in capsys.readouterr().out


@pytest.mark.asyncio
async def test_sticky_pool_is_sticky_per_conversation(tmp_path, capsys):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        return ok_response(request)

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        # First turn, conversation key is same for both
        body = {
            "model": "sticky-pool:gemini-3-flash",
            "messages": [{"role": "system", "content": "persona"}, {"role": "user", "content": "hi"}]
        }
        await client.post("/v1beta/openai/chat/completions", json=body)
        await client.post("/v1beta/openai/chat/completions", json=body)

    # Both turned to the same model
    assert len(set(calls)) == 1
    assert calls[0] in {"gemini-3.6-flash", "gemini-3.8-flash"}
    
    out = capsys.readouterr().out
    assert "[sticky]" in out
    assert "reused" in out


def sticky_body(user: str, model: str = "sticky-pool:gemini-3-flash") -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": user},
        ],
    }


@pytest.mark.asyncio
async def test_plain_pool_still_rebalances_on_every_turn(tmp_path):
    """The original `pool:` contract is untouched by sticky-pool (ADR 0013).

    Two turns of the same Conversation must be free to land on different
    members: the first pick raises that member's RPD, so the next request
    balances onto the sibling. Only `sticky-pool:` opts into reuse.
    """
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        return ok_response(request)

    config = make_config(tmp_path)
    app = make_app(config, handler)
    body = {
        "model": "pool:gemini-3-flash",
        "messages": [
            {"role": "system", "content": "persona"},
            {"role": "user", "content": "same conversation"},
        ],
    }
    async with client_for(app) as client:
        await client.post("/v1beta/openai/chat/completions", json=body)
        await client.post("/v1beta/openai/chat/completions", json=body)

    assert calls == ["gemini-3.6-flash", "gemini-3.8-flash"], (
        "plain pool must keep rotating by RPD; it must not inherit sticky bindings"
    )


@pytest.mark.asyncio
async def test_sticky_and_plain_pool_share_the_same_table(tmp_path):
    """`sticky-pool:x` and `pool:x` address one Pool; only the policy differs."""
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        return ok_response(request)

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        await client.post(
            "/v1beta/openai/chat/completions", json=sticky_body("same")
        )
        await client.post(
            "/v1beta/openai/chat/completions",
            json={**sticky_body("same"), "model": "pool:gemini-3-flash"},
        )

    # Both resolved to members of the one `gemini-3-flash` Pool.
    assert set(calls) <= {"gemini-3.6-flash", "gemini-3.8-flash"}


@pytest.mark.asyncio
async def test_sticky_pool_binds_independently_per_conversation(tmp_path):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        return ok_response(request)

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        # Two different Conversations: the first balances onto whichever is
        # freest; the second sees a different RPD count and may take the other.
        await client.post("/v1beta/openai/chat/completions", json=sticky_body("first"))
        await client.post("/v1beta/openai/chat/completions", json=sticky_body("first"))
        await client.post("/v1beta/openai/chat/completions", json=sticky_body("second"))
        await client.post("/v1beta/openai/chat/completions", json=sticky_body("second"))

    # Each Conversation is internally stable...
    assert calls[0] == calls[1]
    assert calls[2] == calls[3]
    # ...and the two were free to land on different members.
    assert calls[0] != calls[2]


@pytest.mark.asyncio
async def test_sticky_pool_drifts_when_its_member_refuses(tmp_path):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "gemini-3.6-flash" and calls.count("gemini-3.6-flash") == 2:
            payload = {"error": {"message": "high demand"}}
            return streaming_response(503, json.dumps(payload).encode())
        return ok_response(request)

    config = make_config(tmp_path)
    # 3.8 is the busier sibling, so 3.6 is picked first and becomes sticky.
    limiter = RateLimiter(
        {
            "gemini-3.6-flash": RateLimit(rpm=4, tpm=230000),
            "gemini-3.8-flash": RateLimit(rpm=4, tpm=230000),
        },
        clock=lambda: 0.0,
    )
    limiter.admit("gemini-3.8-flash", 200000)
    cooling = Cooldown(60, clock=lambda: 0.0)
    app = make_app(config, handler, limiter=limiter, cooldown=cooling)
    async with client_for(app) as client:
        first = await client.post("/v1beta/openai/chat/completions", json=sticky_body("same"))
        second = await client.post("/v1beta/openai/chat/completions", json=sticky_body("same"))
        third = await client.post("/v1beta/openai/chat/completions", json=sticky_body("same"))

    assert first.status_code == 200
    assert calls[:2] == ["gemini-3.6-flash", "gemini-3.6-flash"], (
        "the second turn must reuse the first model even though its RPD rose"
    )
    assert second.status_code == 503
    assert third.status_code == 200
    assert calls[2] == "gemini-3.8-flash", (
        "a cooled sticky member must yield to a fresh sibling for the next turn"
    )


@pytest.mark.asyncio
async def test_sticky_pool_drifts_when_its_member_is_behind_a_local_wall(tmp_path):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        return ok_response(request)

    config = make_config(tmp_path)
    limiter = RateLimiter(
        {
            "gemini-3.6-flash": RateLimit(rpm=4, tpm=230000),
            "gemini-3.8-flash": RateLimit(rpm=4, tpm=230000),
        },
        clock=lambda: 0.0,
    )
    limiter.admit("gemini-3.8-flash", 200000)
    app = make_app(config, handler, limiter=limiter)
    async with client_for(app) as client:
        await client.post("/v1beta/openai/chat/completions", json=sticky_body("same"))
        # Fill the sticky member's remaining TPM: the next turn cannot admit it.
        remaining = limiter.headroom("gemini-3.6-flash")[0]
        limiter.admit("gemini-3.6-flash", remaining)
        response = await client.post(
            "/v1beta/openai/chat/completions", json=sticky_body("same")
        )

    assert response.status_code == 200
    assert calls == ["gemini-3.6-flash", "gemini-3.8-flash"]


@pytest.mark.asyncio
async def test_sticky_pool_restores_its_binding_after_a_restart(tmp_path):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        return ok_response(request)

    config = make_config(tmp_path)
    first_app = make_app(config, handler)
    async with client_for(first_app) as client:
        await client.post("/v1beta/openai/chat/completions", json=sticky_body("same"))
    chosen = calls[0]

    # A fresh app over the same Facts Store must recall the binding.
    second_app = make_app(config, handler)
    async with client_for(second_app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions", json=sticky_body("same")
        )

    assert response.status_code == 200
    assert calls[1] == chosen, "the seeded binding must survive an app restart"


@pytest.mark.asyncio
async def test_unknown_sticky_pool_is_rejected_locally(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not reach upstream")

    config = make_config(tmp_path)
    app = make_app(config, handler)
    async with client_for(app) as client:
        response = await client.post(
            "/v1beta/openai/chat/completions",
            json=chat_body("sticky-pool:does-not-exist"),
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unknown_pool"
