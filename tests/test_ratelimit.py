from __future__ import annotations

import json
from collections import deque

import httpx

from dsserver.config import Config
from dsserver.ratelimit import RateLimit, RateLimiter

from .conftest import Handler, build_app, client_for, read_records, streaming_response

CHAT_REQUEST = {
    "model": "gemini-3.6-flash",
    "messages": [{"role": "user", "content": "hello world"}],
}
CHAT_RESPONSE = {
    "id": "x",
    "object": "chat.completion",
    "model": "gemini-3.6-flash",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
}


def ok_handler(request: httpx.Request) -> httpx.Response:
    return streaming_response(200, json.dumps(CHAT_RESPONSE).encode())


def test_request_above_ceiling_is_permanent_not_retryable():
    """Waiting cannot fix an oversized prompt, so do not offer a retry_after.

    Regression for 2026-12-04: an empty bucket plus a 235,317-token estimate
    against a 230,000 ceiling returned retry_after=1, and the Client chased
    that one-second tease forever.
    """
    limiter = RateLimiter({"m": RateLimit(rpm=10, tpm=230000)}, clock=lambda: 0.0)

    denied = limiter.admit("m", 235317)
    assert denied.allowed is False
    assert denied.reason == "tpm"
    assert denied.permanent is True
    assert denied.retry_after == 0


def test_empty_bucket_refusal_waits_a_full_window_not_one_second():
    """An empty bucket must not be translated into a one-second tease.

    The oversized case is caught earlier (`Decision.permanent`), so reaching
    `_retry_after` with nothing in the window means the request can only be
    admitted by a fresh window: say 60s, never 1s.
    """
    limiter = RateLimiter({"m": RateLimit(rpm=10, tpm=10)}, clock=lambda: 1000.0)
    wait = limiter._retry_after(deque(), 1000.0, 50, RateLimit(rpm=10, tpm=10))
    assert wait == 60


def test_rpm_ceiling_blocks_further_requests(monkeypatch):
    now = [1000.0]
    limiter = RateLimiter({"m": RateLimit(rpm=2, tpm=999999)}, clock=lambda: now[0])

    assert limiter.admit("m", 1).allowed is True
    assert limiter.admit("m", 1).allowed is True
    denied = limiter.admit("m", 1)
    assert denied.allowed is False
    assert denied.reason == "rpm"
    assert denied.retry_after >= 1


def test_window_release_restores_capacity(monkeypatch):
    now = [1000.0]
    limiter = RateLimiter({"m": RateLimit(rpm=1, tpm=999999)}, clock=lambda: now[0])

    assert limiter.admit("m", 1).allowed is True
    assert limiter.admit("m", 1).allowed is False
    now[0] += 61.0
    assert limiter.admit("m", 1).allowed is True


def test_tpm_ceiling_counts_estimated_tokens():
    limiter = RateLimiter({"m": RateLimit(rpm=10, tpm=10)}, clock=lambda: 0.0)

    assert limiter.admit("m", 6).allowed is True
    denied = limiter.admit("m", 6)
    assert denied.allowed is False
    assert denied.reason == "tpm"


def test_230k_ceiling_admits_request_that_180k_would_reject():
    limiter = RateLimiter({"m": RateLimit(rpm=10, tpm=230000)}, clock=lambda: 0.0)

    assert limiter.admit("m", 200000).allowed is True
    old = RateLimiter({"m": RateLimit(rpm=10, tpm=180000)}, clock=lambda: 0.0)
    assert old.admit("m", 200000).allowed is False


def test_retry_after_skips_past_events_that_still_leave_too_much_usage():
    now = [1000.0]
    limiter = RateLimiter({"m": RateLimit(rpm=10, tpm=10)}, clock=lambda: now[0])

    assert limiter.admit("m", 4).allowed is True
    now[0] += 10.0
    assert limiter.admit("m", 4).allowed is True
    now[0] += 10.0
    assert limiter.admit("m", 2).allowed is True
    now[0] += 5.0

    denied = limiter.admit("m", 5)
    assert denied.allowed is False
    assert denied.reason == "tpm"
    # Expiring only the oldest 4 tokens leaves 6 in the window, which still
    # cannot fit 5 more. The second event leaves at +70s, i.e. 45s from now.
    assert denied.retry_after == 45
    now[0] += denied.retry_after
    assert limiter.admit("m", 5).allowed is True


def test_retry_after_accounts_for_rpm_and_tpm_together():
    now = [1000.0]
    limiter = RateLimiter({"m": RateLimit(rpm=2, tpm=100)}, clock=lambda: now[0])

    assert limiter.admit("m", 10).allowed is True
    now[0] += 5.0
    assert limiter.admit("m", 10).allowed is True
    now[0] += 5.0
    denied = limiter.admit("m", 10)
    assert denied.allowed is False
    assert denied.reason == "rpm"
    assert denied.retry_after == 50
    now[0] += denied.retry_after
    assert limiter.admit("m", 10).allowed is True


def test_unconfigured_model_is_allowed():
    limiter = RateLimiter({"m": RateLimit(rpm=1, tpm=1)}, clock=lambda: 0.0)
    assert limiter.admit("other", 999).allowed is True


def test_model_prefix_is_resolved():
    limiter = RateLimiter({"gemini-3.6-flash": RateLimit(rpm=1, tpm=1)}, clock=lambda: 0.0)
    assert limiter.admit("custom-local:gemini-3.6-flash", 1).allowed is True
    assert limiter.admit("custom-local:gemini-3.6-flash", 1).allowed is False


async def test_local_rejection_records_failure_and_returns_openai_error(config):
    config.rate_limits["gemini-3.6-flash"] = RateLimit(rpm=1, tpm=180000)
    config.deep_paths = ["/v1beta/openai/chat/completions"]
    app = build_app(config, ok_handler)

    async with client_for(app) as client:
        first = await client.post("/v1beta/openai/chat/completions", json=CHAT_REQUEST)
        second = await client.post("/v1beta/openai/chat/completions", json=CHAT_REQUEST)

    assert first.status_code == 200
    assert second.status_code == 429
    payload = second.json()["error"]
    assert payload["code"] == "rpm"
    assert "retry after" in payload["message"]
    assert int(second.headers["retry-after"]) >= 1

    records = read_records(config)
    assert len(records) == 2
    assert records[1]["kind"] == "failure"
    assert records[1]["response"]["source"] == "local"
    assert records[1]["response"]["status"] == 429
    assert "rate limit" in records[1]["response"]["body"]


async def test_upstream_error_body_is_recorded_and_returned(config):
    def handler(request: httpx.Request) -> httpx.Response:
        return streaming_response(503, b'{"error":{"message":"high demand"}}')

    app = build_app(config, handler)
    async with client_for(app) as client:
        response = await client.post("/chat/completions", json=CHAT_REQUEST)

    assert response.status_code == 503
    assert response.json() == {"error": {"message": "high demand"}}
    record = read_records(config)[0]
    assert record["kind"] == "failure"
    assert record["response"]["source"] == "upstream"
    assert record["response"]["body"] == '{"error":{"message":"high demand"}}'
