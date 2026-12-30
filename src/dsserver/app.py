from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid
from collections.abc import Awaitable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse

from .build import build_epub, build_epub_from_document, render_markdown_html
from .chat import ChatRequest, parse_chat_request, parse_chat_response
from .config import Config
from .epub import (
    EpubError,
    EpubPathError,
    convert_path,
    create_folder,
    delete_file,
    delete_folder,
    epub_tree,
    list_epubs,
    move_file,
    rename_folder,
    resolve_epub_path,
    unique_output,
)
from .gui import INDEX_HTML
from .markdown import (
    WARN_FRACTION,
    Conversation,
    ConversationIndex,
    conversation_key,
    reply_text,
    render_conversation,
    smart_zone_limit_label,
    smart_zone_percent,
    write_conversation,
    write_conversations_dir,
    write_index,
)
from .models import (
    CHAT_KIND,
    FAILURE_KIND,
    OTHER_KIND,
    RENDER_MODES,
    RENDER_PLAIN_CODE,
    SAVE_KIND,
    build_chat_response,
    build_client_info,
    build_exchange,
    build_folder,
    build_rename,
    new_id,
)
from .pool import (
    COOLABLE_STATUSES,
    Cooldown,
    is_pool_name,
    is_sticky_pool_name,
    pool_for,
    rewrite_model,
    rpd_counts,
    choose_member,
    Sticky,
)
from .ratelimit import Decision, RateLimiter
from .store import Store
from .stream import StreamResult, tee_sse
from .thinking import completion_to_sse, inject_thinking
from .toolargs import dedupe_tool_call_arguments
from .tokens import (
    MAX_UPLOAD_BYTES,
    Counter,
    TokenCounter,
    TokenError,
    TokenInputError,
    TokenizerUnavailable,
    count_request,
    estimate_upload,
)
from .work import WorkCopyError, WorkStore


# Live-preview tail kept per active request. Large enough to read a paragraph
# of reasoning plus an answer, small enough that polling /api/active stays
# cheap even with several requests in flight.
PREVIEW_LIMIT = 2000


@dataclass
class ActiveRequest:
    """One request currently waiting on the Upstream, as the GUI sees it."""

    id: str
    task: asyncio.Task[Any]
    meta: dict[str, Any]
    started: float
    counter: Counter | None = None
    stop_reason: str | None = None
    done: bool = False
    preview_content: str = ""
    preview_reasoning: str = ""
    output_tokens: int = 0

    def feed_delta(self, kind: str, text: str) -> None:
        """Append a decoded SSE delta to the rolling preview buffer.

        Called synchronously from the SSE accumulator, so string assignment is
        enough — the GIL keeps a concurrent `/api/active` read consistent.
        Token counting is deliberately incremental: encoding each short delta
        is cheap, whereas re-encoding the whole growing buffer on every chunk
        would be quadratic. Counting deltas separately can split a token at a
        boundary, so the total is an estimate — the GUI labels it as such.
        """
        if self.counter is not None and text:
            self.output_tokens += self.counter.count(text)
        if kind == "reasoning":
            self.preview_reasoning = (self.preview_reasoning + text)[-PREVIEW_LIMIT:]
        else:
            self.preview_content = (self.preview_content + text)[-PREVIEW_LIMIT:]

    def public(self) -> dict[str, Any]:
        # `started` is a monotonic clock reading — useless to a human, and
        # meaningless across processes. Report an elapsed count instead.
        return {
            "id": self.id,
            "elapsed_s": round(time.monotonic() - self.started, 1),
            "stop_reason": self.stop_reason,
            "tokens": {
                "input": self.meta.get("estimated_input_tokens"),
                "output": self.output_tokens,
            },
            "preview": {
                "content": self.preview_content,
                "reasoning": self.preview_reasoning,
            },
            **{key: value for key, value in self.meta.items() if key != "started"},
        }


class ActiveRequestRegistry:
    """In-memory pool of Requests that have reached the Upstream.

    The Bridge is a single process, so a plain dict is enough: the GUI reads
    it through ``/api/active`` and posts a Stop through ``/api/active/{id}/stop``.
    Nothing is persisted — a stopped Request already wrote its Records before
    the entry was removed, and a restart is a fresh opinion (ADR 0011).
    """

    def __init__(self) -> None:
        self._entries: dict[str, ActiveRequest] = {}

    def register(
        self,
        task: asyncio.Task[Any],
        meta: dict[str, Any],
        counter: Counter | None = None,
    ) -> ActiveRequest:
        entry = ActiveRequest(
            id=uuid.uuid4().hex[:12],
            task=task,
            meta=dict(meta),
            started=time.monotonic(),
            counter=counter,
        )
        self._entries[entry.id] = entry
        return entry

    def unregister(self, request_id: str) -> None:
        self._entries.pop(request_id, None)

    def cancel(self, request_id: str, reason: str = "manual") -> ActiveRequest | None:
        """Ask the request to stop. Returns the entry when it was still active."""
        entry = self._entries.get(request_id)
        if entry is None or entry.done:
            return None
        entry.stop_reason = reason
        entry.task.cancel()
        return entry

    def list(self) -> list[dict[str, Any]]:
        return [entry.public() for entry in self._entries.values()]


# Closing the Client connection is the most common reason to stop waiting:
# WorkBuddy's own Stop button simply hangs up. Give a short grace period so a
# normal in-process request (and an ASGITransport test client, which reports a
# synthetic disconnect right after the body) finishes before we listen.
DISCONNECT_GRACE_SECONDS = 2.0
DISCONNECT_POLL_SECONDS = 0.5

# Nginx's "client closed request". Not an Upstream status — it tells the Client
# this answer was cut short on purpose, not a model failure to retry blindly.
INTERRUPTED_STATUS = 499


HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


def _brief_error(raw: bytes) -> str:
    """Pull a short human-readable message from an upstream error body.

    Upstreams return either ``{"error":{"message":...}}`` or a bare message.
    Console logs want the message alone, not the entire JSON blob.
    """
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return " ".join(text.split())[:160]
    # Some upstreams wrap the error in a single-element list.
    if isinstance(data, list) and data:
        data = data[0]
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        message = error.get("message")
    elif isinstance(error, str):
        message = error
    elif isinstance(data, dict):
        message = data.get("message")
    else:
        message = None
    if isinstance(message, str) and message.strip():
        return " ".join(message.split())[:160]
    return " ".join(text.split())[:160]

UPSTREAM_TIMEOUT = httpx.Timeout(600.0, connect=30.0)

# Console summaries are written only after a response lands. A slow upstream
# (a 7-minute Gemini thinking replay, for one) therefore looks like a dead
# Bridge in a `log-view -Follow` window. A line every few seconds keeps the
# wait visible. Kept as a constant so tests can shrink it.
HEARTBEAT_INTERVAL = 5.0

# How close an estimate may come to a model's TPM ceiling before the console
# shouts. A request at or above the ceiling is already unadmittable; this is
# the earlier warning, so the conversation can still be compacted in time.
CONTEXT_DANGER_FRACTION = 0.9

SAVE_PATH = "/save/chat/completions"
SAVE_ALIAS_PATH = "/save"
SAVE_MARKER = "saved"
UPLOAD_LIMIT_MESSAGE = f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB"


def _rate_limit_error(decision: Decision) -> dict[str, Any]:
    reason = decision.reason or "rate_limit"
    limit = decision.limit
    ceiling = f"{limit.rpm}/min" if reason == "rpm" and limit else (
        f"{limit.tpm:,} tokens/min" if limit else "limit"
    )
    return {
        "error": {
            "message": (
                f"DSServer rate limit: {reason} ceiling {ceiling} exceeded; "
                f"retry after {decision.retry_after}s"
            ),
            "type": "rate_limit_error",
            "code": reason,
            "retry_after": decision.retry_after,
        }
    }


def _request_too_large_error(
    estimated_input: int | None, ceiling: int, model: str | None
) -> dict[str, Any]:
    """Explain an unadmittable request instead of pretending a retry will help.

    A prompt larger than the per-model TPM ceiling is refused by every window,
    so a 429 with a ``retry_after`` would loop the Client forever. This is a
    size problem, not a pacing problem: the only fix is a smaller prompt, so
    say that in the body the Client actually shows its user.
    """
    size = f"{estimated_input:,} tokens" if estimated_input is not None else "too many tokens"
    return {
        "error": {
            "message": (
                f"DSServer context too large: this request is ~{size}, above the "
                f"{ceiling:,} tokens/min ceiling for {model}. Waiting will not help — "
                "compact the conversation (or start a new one) and resend."
            ),
            "type": "invalid_request_error",
            "code": "prompt_too_large",
            "estimated_input_tokens": estimated_input,
            "ceiling_tokens": ceiling,
        }
    }


def _transport_error(error: httpx.TransportError) -> dict[str, Any]:
    """Build an OpenAI-style body for a failed upstream transport.

    A transport error means no HTTP response ever arrived, so there is no
    upstream body to forward: the Bridge has to speak in the Client's own
    dialect. The exception class is kept in ``code`` and in the message so the
    failure is diagnosable from the Facts Store alone.
    """
    timeout = isinstance(error, httpx.TimeoutException)
    detail = " ".join(str(error).split())[:160] or "no detail"
    return {
        "error": {
            "message": (
                f"DSServer upstream {'timeout' if timeout else 'transport error'}: "
                f"{type(error).__name__}: {detail}"
            ),
            "type": "timeout_error" if timeout else "upstream_error",
            "code": type(error).__name__,
        }
    }


def _save_reply(messages: list[dict[str, Any]], tokens: int | None) -> str:
    marker = SAVE_MARKER if tokens is None else f"{SAVE_MARKER} · {tokens:,} tokens"
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        text = reply_text(message.get("content"))
        if text:
            return f"{text}\n{marker}"
        break
    return marker


def _sse_data(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


async def _save_sse(completion_id: str, model: str, reply: str) -> AsyncIterator[bytes]:
    base = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
    }
    yield _sse_data({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
    yield _sse_data({**base, "choices": [{"index": 0, "delta": {"content": reply}, "finish_reason": None}]})
    yield _sse_data({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    yield b"data: [DONE]\n\n"


def _forward_request_headers(headers: Mapping[str, str]) -> dict[str, str]:
    forwarded: dict[str, str] = {}
    for name, value in headers.items():
        lowered = name.lower()
        if lowered in HOP_BY_HOP_HEADERS or lowered == "accept-encoding":
            continue
        forwarded[name] = value
    return forwarded


def _forward_response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {name: value for name, value in headers.items() if name.lower() not in HOP_BY_HOP_HEADERS}


def _conversation_summary(conversation: Conversation, folder: str) -> dict[str, Any]:
    return {
        "key": conversation.key,
        "branch": conversation.branch,
        "name": conversation.name or conversation.title,
        "title": conversation.title,
        "date": conversation.date,
        "turns": len(conversation.turns),
        "filename": conversation.filename,
        "folder": folder,
    }


def _epub_filename(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    name = value.strip()
    if not name or name in (".", "..") or Path(name).name != name:
        return None
    return name


async def read_json_object(request: Request) -> dict[str, Any] | JSONResponse:
    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse({"error": "invalid JSON body"}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "invalid JSON body"}, status_code=400)
    return payload


def _passthrough(upstream_response: httpx.Response) -> StreamingResponse:
    async def relay() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream_response.aiter_raw():
                yield chunk
        finally:
            await upstream_response.aclose()

    return StreamingResponse(
        relay(),
        status_code=upstream_response.status_code,
        headers=_forward_response_headers(upstream_response.headers),
    )


async def _read_raw(upstream_response: httpx.Response) -> bytes:
    raw = b"".join([chunk async for chunk in upstream_response.aiter_raw()])
    await upstream_response.aclose()
    return raw


@asynccontextmanager
async def _upstream_heartbeat(
    label: str, since: float | None = None
) -> AsyncIterator[None]:
    """Print a heartbeat every HEARTBEAT_INTERVAL seconds until the caller exits.

    Used around the two phases that can block on a slow upstream: waiting for
    response headers (`client.send`) and reading a buffered body (thinking
    replay). ``since`` keeps the elapsed count continuous across both phases.
    Emits nothing when the upstream answers before the first tick.
    """
    started = time.perf_counter() if since is None else since

    async def pulse() -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL)
            waited = int(time.perf_counter() - started)
            import datetime
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            print(f"[wait] {timestamp} {label} | upstream pending | {waited}s", flush=True)

    task = asyncio.create_task(pulse())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


def create_app(
    config: Config,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
    token_counter: Counter | None = None,
    rate_limiter: RateLimiter | None = None,
    cooldown: Cooldown | None = None,
    sticky: Sticky | None = None,
    *,
    enable_disconnect_watch: bool = True,
) -> FastAPI:
    counter = token_counter if token_counter is not None else TokenCounter(config.tokenizer_dir)
    limiter = rate_limiter if rate_limiter is not None else RateLimiter(config.rate_limits)
    cooling = cooldown if cooldown is not None else Cooldown(config.cooldown_seconds)
    sticky = sticky if sticky is not None else Sticky()
    store = Store(config.log_path)
    sticky.seed(store.records, config.pools, conversation_key)
    client = httpx.AsyncClient(
        base_url=config.upstream_base_url,
        transport=upstream_transport,
        timeout=UPSTREAM_TIMEOUT,
        headers={"accept-encoding": "identity"},
    )
    registry = ActiveRequestRegistry()
    index = ConversationIndex.from_records(store.records)
    write_conversations_dir(config, index.conversations)
    write_index(config, index.conversations)
    config.epub_inbox_dir.mkdir(parents=True, exist_ok=True)
    config.epub_out_dir.mkdir(parents=True, exist_ok=True)
    config.epub_work_dir.mkdir(parents=True, exist_ok=True)
    work_store = WorkStore(config.epub_work_dir)
    write_lock = asyncio.Lock()
    upstream_host = urlsplit(config.upstream_base_url).netloc

    def rebuild_index() -> None:
        nonlocal index
        index = ConversationIndex.from_records(store.records)
        write_conversations_dir(config, index.conversations)
        write_index(config, index.conversations)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await client.aclose()

    app = FastAPI(lifespan=lifespan)
    app.state.config = config
    app.state.client = client
    app.state.store = store

    def log_chat_tokens(record: dict[str, Any]) -> None:
        kind = record.get("kind")
        if kind not in (CHAT_KIND, SAVE_KIND):
            return
        response = record.get("response") or {}
        meta = record.get("meta") or {}
        usage = response.get("usage") or {}
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        total = usage.get("total_tokens")
        if prompt is None and completion is None and total is None:
            return
        request = record.get("request") or {}
        model = request.get("model") or "?"
        resolved = meta.get("resolved_model")
        if resolved and resolved != model:
            model = f"{model}->{resolved}"
        status = response.get("status")
        latency = meta.get("latency_ms")
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        tag = f"[{kind}] {timestamp} {model}"
        parts = [tag]
        if status is not None:
            parts.append(f"status={status}")
        if prompt is not None:
            parts.append(f"prompt={prompt:,}")
        if completion is not None:
            parts.append(f"completion={completion:,}")
        if total is not None:
            parts.append(f"total={total:,}")
        percent = smart_zone_percent(prompt, config.smart_zone_tokens)
        if percent is not None:
            limit = smart_zone_limit_label(config.smart_zone_tokens)
            parts.append(f"ctx={prompt:,}/{limit} ({percent}%)")
        estimated = meta.get("estimated_input_tokens")
        if estimated is not None:
            parts.append(f"est={estimated:,}")
            if prompt is not None:
                parts.append(f"gap={prompt - int(estimated):+,}")
        finish = response.get("finish_reason")
        if finish is not None:
            parts.append(f"finish={finish}")
        messages = request.get("messages")
        if isinstance(messages, list):
            parts.append(f"msgs={len(messages)}")
        tools = request.get("tools")
        if isinstance(tools, list) and tools:
            parts.append(f"tools={len(tools)}")
        if request.get("stream"):
            parts.append("stream")
        if meta.get("thinking_replay"):
            parts.append("replay")
        if latency is not None:
            parts.append(f"{latency}ms")
        print(" | ".join(parts), flush=True)
        warn_context_size(prompt, estimated, resolved or request.get("model") or "")

    def warn_context_size(
        prompt: int | None, estimated: int | None, model: str
    ) -> None:
        """Say out loud when a conversation is heading for a wall.

        Both walls are silent until they hit: the smart zone is only a label
        in the markdown, and the TPM ceiling only surfaces as a rejection on
        the *next* request. Because the next request repeats the same
        conversation, a prompt that is already close is a promise of an
        upcoming refusal — so warn while a smaller prompt can still be sent.
        """
        if prompt is None:
            return
        percent = smart_zone_percent(prompt, config.smart_zone_tokens)
        if percent is not None and percent >= WARN_FRACTION * 100:
            limit_label = smart_zone_limit_label(config.smart_zone_tokens)
            print(
                f"[warn] ctx={prompt:,}/{limit_label} ({percent}%) | "
                f"past the {WARN_FRACTION:.0%} mark of the smart zone | "
                "compact the conversation before it outgrows the request budget",
                flush=True,
            )
        ceiling = limiter.ceiling(model)
        size = estimated if estimated is not None else prompt
        if ceiling and size and size >= ceiling * CONTEXT_DANGER_FRACTION:
            print(
                f"[danger] est={size:,} vs ceiling={ceiling:,} for {model} | "
                "the next request will be refused as too large; "
                "compact the conversation or start a new one",
                flush=True,
            )

    def log_failure(
        status: int,
        source: str,
        raw: bytes,
        latency: int,
        chat_request: ChatRequest | None,
        dimension: str | None,
        retry_after: int | None,
        estimated_input_tokens: int | None,
        resolved_model: str | None = None,
        attempts: list[dict[str, Any]] | None = None,
    ) -> None:
        model = chat_request.model if chat_request is not None else "?"
        if resolved_model and resolved_model != model:
            model = f"{model}->{resolved_model}"
        # A 413 is not a wall to wait out: it is a prompt that no window can
        # ever fit. Tag it apart from `[failure]` so it cannot be mistaken for
        # the retryable 429 that used to fill the log.
        tag = "too-large" if status == 413 else "failure"
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        tag_str = f"[{tag}] {timestamp} {model}"
        parts = [tag_str, f"status={status}", f"source={source}"]
        if dimension is not None:
            parts.append(f"dim={dimension}")
        if retry_after is not None:
            parts.append(f"retry_after={retry_after}s")
        # A pool-level 429 names the virtual model; without the member
        # breakdown it reads as if the Pool itself were rate limited. Show
        # which real models were behind which wall, and for how long.
        if attempts:
            blocked = ",".join(
                f"{a.get('model', '?')}:{a.get('reason') or '?'}"
                f"/{a.get('retry_after', 0)}s"
                for a in attempts
            )
            parts.append(f"blocked={blocked}")
        if estimated_input_tokens is not None:
            parts.append(f"est={estimated_input_tokens:,}")
        parts.append(f"{latency}ms")
        brief = _brief_error(raw)
        if brief:
            parts.append(f"msg={brief}")
        print(" | ".join(parts), flush=True)

    def cool_down(model: str | None, status: int) -> None:
        """Take a real model out of Pool rotation for a short window.

        Only an Upstream refusal gets here: a local 429 means this Bridge is
        saturated, which says nothing about a sibling's health. The Client
        still receives the original error verbatim (ADR 0010); cooling only
        steers the *next* attempt away from a model that just refused.
        """
        if model is None or is_pool_name(model) or status not in COOLABLE_STATUSES:
            return
        if cooling.seconds <= 0:
            return
        cooling.mark(model)
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[cool] {timestamp} {model} | status={status} | {cooling.seconds:g}s", flush=True)

    def remember_sticky(record: dict[str, Any]) -> None:
        """Bind a sticky Conversation to the model that actually answered.

        A successful chat Record is the same evidence a restart seeds from
        (ADR 0013), so the live and the restarted views never disagree.
        """
        if record.get("kind") != CHAT_KIND:
            return
        meta = record.get("meta") or {}
        if meta.get("interrupted") or meta.get("rpd_exempt"):
            return
        requested = meta.get("requested_model")
        resolved = meta.get("resolved_model")
        if not isinstance(requested, str) or not is_sticky_pool_name(requested):
            return
        if not isinstance(resolved, str):
            return
        pool = pool_for(requested, config.pools)
        if pool is None or resolved not in pool.members:
            return
        messages = (record.get("request") or {}).get("messages")
        if not isinstance(messages, list):
            return
        key = conversation_key(messages)
        previous = sticky.get(key, requested)
        action = "reused" if previous == resolved else "drift" if previous else "new"
        sticky.bind(key, requested, resolved)
        record["meta"]["sticky"] = action
        import datetime
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[sticky] {stamp} {resolved} | conv={key[:8]} | {action}", flush=True)

    async def persist(record: dict[str, Any], markdown: bool) -> None:
        async with write_lock:
            remember_sticky(record)
            await store.append(record)
            log_chat_tokens(record)
            conversation = index.apply(record)
            if markdown:
                if conversation is not None:
                    write_conversation(config, conversation)
                write_index(config, index.conversations)

    async def record_other(request: Request, status: int, latency_ms: int) -> None:
        record = build_exchange(
            OTHER_KIND,
            build_client_info(request.headers, config.header_whitelist),
            {"method": request.method, "path": request.url.path},
            {"status": status},
            {"latency_ms": latency_ms, "upstream": upstream_host},
        )
        await persist(record.to_dict(), markdown=False)

    async def record_failure(
        request: Request,
        chat_request: ChatRequest | None,
        status: int,
        raw: bytes,
        latency: int,
        *,
        source: str,
        dimension: str | None = None,
        retry_after: int | None = None,
        estimated_input_tokens: int | None = None,
        meta_extra: dict[str, Any] | None = None,
    ) -> None:
        request_dict: dict[str, Any] = {
            "method": request.method,
            "path": request.url.path,
        }
        if chat_request is not None:
            request_dict.update({
                "model": chat_request.model,
                "stream": chat_request.stream,
                "messages": chat_request.messages,
            })
        response: dict[str, Any] = {
            "status": status,
            "body": raw.decode("utf-8", errors="replace"),
            "source": source,
        }
        meta: dict[str, Any] = {"latency_ms": latency, "upstream": upstream_host}
        if meta_extra:
            meta.update(meta_extra)
        if dimension is not None:
            meta["limit_dimension"] = dimension
        if retry_after is not None:
            meta["retry_after"] = retry_after
        if estimated_input_tokens is not None:
            meta["estimated_input_tokens"] = estimated_input_tokens
        record = build_exchange(
            FAILURE_KIND,
            build_client_info(request.headers, config.header_whitelist),
            request_dict,
            response,
            meta,
        )
        resolved_for_log = (
            meta_extra.get("resolved_model") if isinstance(meta_extra, dict) else None
        )
        attempts_for_log = (
            meta_extra.get("pool_attempts") if isinstance(meta_extra, dict) else None
        )
        log_failure(
            status, source, raw, latency, chat_request, dimension, retry_after,
            estimated_input_tokens, resolved_model=resolved_for_log,
            attempts=attempts_for_log,
        )
        await persist(record.to_dict(), markdown=False)

    def select_conversations(raw_items: Any) -> list[Conversation] | JSONResponse:
        if not isinstance(raw_items, list) or not raw_items:
            return JSONResponse({"error": "conversations is required"}, status_code=400)
        selected: list[Conversation] = []
        for item in raw_items:
            if not isinstance(item, dict):
                return JSONResponse({"error": "invalid conversation entry"}, status_code=400)
            key = item.get("key")
            if not isinstance(key, str):
                return JSONResponse({"error": "invalid conversation entry"}, status_code=400)
            try:
                branch = int(item.get("branch", 0) or 0)
            except (TypeError, ValueError):
                return JSONResponse({"error": "branch must be an integer"}, status_code=400)
            conversation = index.get(key, branch)
            if conversation is None:
                return JSONResponse({"error": "unknown conversation"}, status_code=404)
            selected.append(conversation)
        return selected

    @app.get("/", response_class=HTMLResponse)
    async def gui_root() -> HTMLResponse:
        return HTMLResponse(INDEX_HTML, headers={"Cache-Control": "no-cache"})

    @app.get("/api/active")
    async def active_requests() -> JSONResponse:
        """Requests currently waiting on an Upstream, for the Stop panel."""
        return JSONResponse({"active": registry.list()})

    @app.post("/api/active/{request_id}/stop")
    async def stop_request(request_id: str) -> JSONResponse:
        """Pull the plug on one active request. RPD still counts it."""
        entry = registry.cancel(request_id, reason="manual")
        if entry is None:
            return JSONResponse(
                {"ok": False, "error": "request is not active"}, status_code=404
            )
        return JSONResponse({"ok": True, "id": request_id, "model": entry.meta.get("model")})

    @app.post("/api/tokens")
    async def count_tokens(request: Request) -> Response:
        filename = request.query_params.get("filename") or "upload.txt"
        encoding = request.query_params.get("encoding") or "utf-8"
        raw = request.query_params.get("raw", "").lower() in {"1", "true", "yes", "on"}
        length = request.headers.get("content-length")
        if length is not None:
            try:
                if int(length) > MAX_UPLOAD_BYTES:
                    return JSONResponse({"error": UPLOAD_LIMIT_MESSAGE}, status_code=413)
            except ValueError:
                pass
        data = await request.body()
        if len(data) > MAX_UPLOAD_BYTES:
            return JSONResponse({"error": UPLOAD_LIMIT_MESSAGE}, status_code=413)
        try:
            estimate = await asyncio.to_thread(
                estimate_upload,
                data,
                filename,
                encoding=encoding,
                raw=raw,
                counter=counter,
                smart_zone=config.smart_zone_tokens,
            )
        except TokenInputError as error:
            return JSONResponse({"error": str(error)}, status_code=422)
        except (TokenizerUnavailable, OSError) as error:
            return JSONResponse({"error": str(error)}, status_code=503)
        return JSONResponse(estimate.to_dict())

    @app.get("/api/conversations")
    async def list_conversations() -> list[dict[str, Any]]:
        return [
            _conversation_summary(conversation, index.folder_of(conversation))
            for conversation in index.conversations
        ]

    @app.post("/api/conversations/{key}/rename")
    async def rename_conversation(key: str, request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            return JSONResponse({"error": "name is required"}, status_code=400)
        try:
            branch = int(payload.get("branch", 0) or 0)
        except (TypeError, ValueError):
            return JSONResponse({"error": "branch must be an integer"}, status_code=400)

        trimmed = name.strip()
        async with write_lock:
            before = index.get(key, branch)
            if before is None:
                return JSONResponse({"error": "unknown conversation"}, status_code=404)
            if index.name_in_use(trimmed, before):
                return JSONResponse(
                    {"error": f'name "{trimmed}" is already used by another conversation'},
                    status_code=409,
                )
            old_filename = before.filename
            record = build_rename(key, branch, trimmed)
            await store.append(record)
            conversation = index.apply(record)
            if conversation is None:
                return JSONResponse({"error": "rename could not be applied"}, status_code=409)
            write_conversation(config, conversation)
            if old_filename != conversation.filename:
                stale = config.conversations_dir / old_filename
                stale.unlink(missing_ok=True)
            write_index(config, index.conversations)
        return JSONResponse(_conversation_summary(conversation, index.folder_of(conversation)))

    @app.get("/api/conversations/{key}/content")
    async def conversation_content(key: str, branch: int = 0) -> Response:
        conversation = index.get(key, branch)
        if conversation is None:
            return JSONResponse({"error": "unknown conversation"}, status_code=404)
        markdown = render_conversation(conversation, config.smart_zone_tokens)
        mode = index.render_mode_of(conversation)
        return JSONResponse(
            {
                "name": conversation.name or conversation.title,
                "filename": conversation.filename,
                "content": markdown,
                "html": render_markdown_html(markdown, plain_code=(mode == RENDER_PLAIN_CODE)),
                "render": mode,
            }
        )

    @app.delete("/api/conversations/{key}")
    async def purge_conversation(key: str, branch: int = 0) -> Response:
        async with write_lock:
            conversation = index.get(key, branch)
            if conversation is None:
                return JSONResponse({"error": "unknown conversation"}, status_code=404)
            removed = await store.purge(set(conversation.record_ids))
            rebuild_index()
        return JSONResponse({"deleted": True, "removed_records": removed})

    @app.get("/api/folders")
    async def list_folders() -> JSONResponse:
        return JSONResponse({"folders": index.folders()})

    @app.post("/api/folders")
    async def create_conversation_folder(request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            return JSONResponse({"error": "name is required"}, status_code=400)
        parent = payload.get("parent") or ""
        if not isinstance(parent, str):
            return JSONResponse({"error": "parent must be a string"}, status_code=400)
        if not index.has_folder(parent):
            return JSONResponse({"error": "unknown parent folder"}, status_code=404)
        folder_id = new_id()
        record = build_folder("create", folder_id, name=name.strip(), parent=parent)
        await persist(record, markdown=False)
        return JSONResponse({"id": folder_id, "name": name.strip(), "parent": parent})

    @app.patch("/api/folders/{folder_id}")
    async def rename_conversation_folder(folder_id: str, request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            return JSONResponse({"error": "name is required"}, status_code=400)
        if not index.has_folder(folder_id):
            return JSONResponse({"error": "unknown folder"}, status_code=404)
        record = build_folder("rename", folder_id, name=name.strip())
        await persist(record, markdown=False)
        return JSONResponse({"id": folder_id, "name": name.strip()})

    @app.delete("/api/folders/{folder_id}")
    async def delete_conversation_folder(folder_id: str) -> Response:
        if not index.has_folder(folder_id):
            return JSONResponse({"error": "unknown folder"}, status_code=404)
        record = build_folder("delete", folder_id)
        await persist(record, markdown=False)
        return JSONResponse({"id": folder_id, "deleted": True})

    @app.post("/api/folders/{folder_id}/render")
    async def set_conversation_folder_render(folder_id: str, request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        mode = payload.get("mode")
        if mode not in RENDER_MODES:
            return JSONResponse({"error": "unknown render mode"}, status_code=400)
        if not index.has_folder(folder_id):
            return JSONResponse({"error": "unknown folder"}, status_code=404)
        record = build_folder("render", folder_id, mode=mode)
        await persist(record, markdown=False)
        return JSONResponse({"id": folder_id, "render": mode})

    @app.post("/api/conversations/{key}/folder")
    async def assign_conversation_folder(key: str, request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        try:
            branch = int(payload.get("branch", 0) or 0)
        except (TypeError, ValueError):
            return JSONResponse({"error": "branch must be an integer"}, status_code=400)
        folder = payload.get("folder") or ""
        if not isinstance(folder, str):
            return JSONResponse({"error": "folder must be a string"}, status_code=400)
        conversation = index.get(key, branch)
        if conversation is None:
            return JSONResponse({"error": "unknown conversation"}, status_code=404)
        if not index.has_folder(folder):
            return JSONResponse({"error": "unknown folder"}, status_code=404)
        record = build_folder("assign", folder, key=key, branch=branch)
        await persist(record, markdown=False)
        return JSONResponse(_conversation_summary(conversation, index.folder_of(conversation)))

    @app.get("/api/epub/files")
    async def list_epub_files() -> dict[str, list[str]]:
        return {
            "inbox": list_epubs(config.epub_inbox_dir),
            "out": list_epubs(config.epub_out_dir),
        }

    @app.get("/api/epub/tree")
    async def epub_library_tree() -> Response:
        roots = epub_tree(config.epub_dir)
        names = {entry["id"]: entry["name"] for entry in work_store.list()}
        for root in roots:
            if root.get("name") != "work":
                continue
            for child in root.get("children", []):
                work_id = Path(child["path"]).stem
                if work_id in names:
                    child["name"] = names[work_id]
        return JSONResponse({"roots": roots})

    @app.post("/api/epub/folder")
    async def create_epub_folder(request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        path = payload.get("path")
        if not isinstance(path, str) or not path.strip():
            return JSONResponse({"error": "path is required"}, status_code=400)
        try:
            create_folder(config.epub_dir, path)
        except EpubPathError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        return JSONResponse({"created": path})

    @app.post("/api/epub/folder/rename")
    async def rename_epub_folder(request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        source = payload.get("from")
        target = payload.get("to")
        if not isinstance(source, str) or not isinstance(target, str):
            return JSONResponse({"error": "from and to are required"}, status_code=400)
        try:
            rename_folder(config.epub_dir, source, target)
        except EpubPathError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        return JSONResponse({"renamed": target})

    @app.delete("/api/epub/folder")
    async def delete_epub_folder(path: str) -> Response:
        try:
            delete_folder(config.epub_dir, path)
        except EpubPathError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        return JSONResponse({"deleted": path})

    @app.post("/api/epub/move")
    async def move_epub_file(request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        source = payload.get("from")
        target = payload.get("to")
        if not isinstance(source, str) or not isinstance(target, str):
            return JSONResponse({"error": "from and to are required"}, status_code=400)
        try:
            move_file(config.epub_dir, source, target)
        except EpubPathError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        return JSONResponse({"moved": target})

    @app.delete("/api/epub/file")
    async def delete_epub_file(path: str) -> Response:
        try:
            delete_file(config.epub_dir, path)
        except EpubPathError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        return JSONResponse({"deleted": path})

    @app.post("/api/epub/convert")
    async def convert_epub_file(request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        rel = payload.get("path")
        if rel is None:
            name = payload.get("name")
            if name is None:
                return JSONResponse({"error": "path is required"}, status_code=400)
            rel = "inbox/" + str(name)
        try:
            source = resolve_epub_path(config.epub_dir, rel, roots=("inbox",))
        except EpubPathError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        if not source.exists():
            return JSONResponse({"error": f"path not found: {rel}"}, status_code=404)
        try:
            result = convert_path(config.epub_dir, rel)
        except EpubError as error:
            return JSONResponse({"error": str(error)}, status_code=422)
        if result["kind"] == "file":
            return JSONResponse({"input": result["input"], "output": result["output"]})
        return JSONResponse({"converted": result["converted"], "failed": result["failed"]})

    @app.post("/api/epub/upload")
    async def upload_epub(request: Request) -> Response:
        name = _epub_filename(request.query_params.get("name"))
        if name is None:
            return JSONResponse({"error": "name is required"}, status_code=400)
        if Path(name).suffix.lower() != ".epub":
            return JSONResponse({"error": "file must be an .epub"}, status_code=400)
        directory = config.epub_inbox_dir
        target_dir = request.query_params.get("dir")
        if target_dir:
            try:
                directory = resolve_epub_path(config.epub_dir, target_dir, roots=("inbox",))
            except EpubPathError as error:
                return JSONResponse({"error": str(error)}, status_code=400)
            if not directory.is_dir():
                return JSONResponse({"error": f"folder not found: {target_dir}"}, status_code=404)
        directory.mkdir(parents=True, exist_ok=True)
        destination = unique_output(directory, name)
        destination.write_bytes(await request.body())
        return JSONResponse({"name": destination.name})

    @app.post("/api/epub/scan")
    async def scan_epub_inbox() -> JSONResponse:
        try:
            result = convert_path(config.epub_dir, "inbox")
        except EpubError as error:
            return JSONResponse(
                {"converted": [], "failed": [{"input": "inbox", "error": str(error)}]}
            )
        return JSONResponse({"converted": result["converted"], "failed": result["failed"]})

    @app.get("/api/epub/file")
    async def download_epub_file(path: str) -> Response:
        try:
            target = resolve_epub_path(config.epub_dir, path, roots=("inbox", "out"))
        except EpubPathError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        if not target.is_file():
            return JSONResponse({"error": f"file not found: {path}"}, status_code=404)
        return FileResponse(target, media_type="application/epub+zip", filename=target.name)

    @app.get("/api/epub/out/{name}")
    async def download_epub(name: str) -> Response:
        safe = _epub_filename(name)
        if safe is None:
            return JSONResponse({"error": "invalid name"}, status_code=400)
        path = config.epub_out_dir / safe
        if not path.is_file():
            return JSONResponse({"error": f"file not found: {safe}"}, status_code=404)
        return FileResponse(path, media_type="application/epub+zip", filename=safe)

    @app.get("/api/epub/work")
    async def list_work_copies() -> Response:
        return JSONResponse({"work": work_store.list()})

    @app.post("/api/epub/work")
    async def create_work_copy(request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload

        selected = select_conversations(payload.get("conversations"))
        if isinstance(selected, JSONResponse):
            return selected

        name = payload.get("name")
        if name is not None and not isinstance(name, str):
            return JSONResponse({"error": "name must be a string"}, status_code=400)

        content = "\n\n".join(
            render_conversation(conversation, config.smart_zone_tokens) for conversation in selected
        )
        work_id = work_store.create(content, name)
        return JSONResponse(
            {"id": work_id, "name": work_store.name(work_id), "content": content}
        )

    @app.get("/api/epub/work/{work_id}")
    async def read_work_copy(work_id: str) -> Response:
        try:
            content = work_store.read(work_id)
        except WorkCopyError:
            return JSONResponse({"error": "unknown work copy"}, status_code=404)
        return JSONResponse({"id": work_id, "content": content})

    @app.patch("/api/epub/work/{work_id}")
    async def rename_work_copy(work_id: str, request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            return JSONResponse({"error": "name is required"}, status_code=400)
        try:
            work_store.rename(work_id, name)
        except WorkCopyError:
            return JSONResponse({"error": "unknown work copy"}, status_code=404)
        return JSONResponse({"id": work_id, "name": name.strip()})

    @app.get("/api/epub/work/{work_id}/download")
    async def download_work_copy(work_id: str) -> Response:
        try:
            content = work_store.read(work_id)
        except WorkCopyError:
            return JSONResponse({"error": "unknown work copy"}, status_code=404)
        headers = {"Content-Disposition": f'attachment; filename="{work_id}.md"'}
        return Response(content=content, media_type="text/markdown", headers=headers)

    @app.put("/api/epub/work/{work_id}")
    async def save_work_copy(work_id: str, request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        content = payload.get("content")
        if not isinstance(content, str):
            return JSONResponse({"error": "content is required"}, status_code=400)
        try:
            work_store.save(work_id, content)
        except WorkCopyError:
            return JSONResponse({"error": "unknown work copy"}, status_code=404)
        return JSONResponse({"id": work_id, "content": content})

    @app.delete("/api/epub/work/{work_id}")
    async def discard_work_copy(work_id: str) -> Response:
        try:
            work_store.discard(work_id)
        except WorkCopyError:
            return JSONResponse({"error": "unknown work copy"}, status_code=404)
        return JSONResponse({"id": work_id, "discarded": True})

    @app.post("/api/epub/build")
    async def build_epub_book(request: Request) -> Response:
        payload = await read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload

        title = payload.get("title")
        if title is not None and not isinstance(title, str):
            return JSONResponse({"error": "title must be a string"}, status_code=400)

        work_id = payload.get("work")
        if work_id is not None:
            if not isinstance(work_id, str):
                return JSONResponse({"error": "work must be a string"}, status_code=400)
            try:
                markdown = work_store.read(work_id)
                work_title = title.strip() if isinstance(title, str) and title.strip() else work_store.name(work_id)
            except WorkCopyError:
                return JSONResponse({"error": "unknown work copy"}, status_code=404)
            try:
                book = build_epub_from_document(markdown, config.epub_out_dir, title=work_title)
            except EpubError as error:
                return JSONResponse({"error": str(error)}, status_code=422)
            return JSONResponse({"output": book.path.name, "title": book.title})

        selected = select_conversations(payload.get("conversations"))
        if isinstance(selected, JSONResponse):
            return selected

        try:
            book = build_epub(selected, config.epub_out_dir, title=title)
        except EpubError as error:
            return JSONResponse({"error": str(error)}, status_code=422)
        return JSONResponse({"output": book.path.name, "title": book.title})

    @app.post(SAVE_ALIAS_PATH)
    @app.post(SAVE_PATH)
    async def save_only(request: Request) -> Response:
        body = await request.body()
        try:
            chat_request = parse_chat_request(body)
        except (ValueError, TypeError):
            return JSONResponse({"error": "invalid chat request"}, status_code=400)

        try:
            tokens = await asyncio.to_thread(
                count_request, chat_request.messages, counter, chat_request.tools
            )
        except (TokenError, OSError) as error:
            import datetime
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            print(f"[save] {timestamp} token estimate unavailable: {error}", file=sys.stderr, flush=True)
            tokens = None
        message = {
            "role": "assistant",
            "content": _save_reply(chat_request.messages, tokens),
        }
        record = build_exchange(
            SAVE_KIND,
            build_client_info(request.headers, config.header_whitelist),
            chat_request.to_request_dict(request.url.path),
            build_chat_response(200, None, "stop", message),
            {"upstream": None},
        )
        await persist(record.to_dict(), markdown=True)

        if chat_request.stream:
            return StreamingResponse(
                _save_sse(record.id, chat_request.model or "", message["content"]),
                media_type="text/event-stream",
            )

        completion = {
            "id": record.id,
            "object": "chat.completion",
            "model": chat_request.model or "",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": None,
        }
        return JSONResponse(completion)

    @app.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    )
    async def proxy(full_path: str, request: Request) -> Response:
        body = await request.body()
        query = request.url.query
        target = f"/{full_path}"
        if query:
            target = f"{target}?{query}"

        is_deep = request.method == "POST" and request.url.path in config.deep_paths
        chat_request: ChatRequest | None = None
        if is_deep:
            try:
                chat_request = parse_chat_request(body)
            except (ValueError, TypeError):
                chat_request = None

        estimated_input: int | None = None
        routing_meta: dict[str, Any] = {}
        if chat_request is not None:
            try:
                estimated_input = count_request(
                    chat_request.messages, counter, chat_request.tools
                )
            except TokenError:
                estimated_input = None

            requested_model = chat_request.model
            pool = pool_for(requested_model, config.pools)
            if is_pool_name(requested_model) and pool is None:
                payload = {
                    "error": {
                        "message": f"unknown model pool: {requested_model}",
                        "type": "invalid_request_error",
                        "code": "unknown_pool",
                    }
                }
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                await record_failure(request, chat_request, 400, raw, 0, source="local")
                return JSONResponse(payload, status_code=400)

            resolved_model = requested_model
            attempts: list[dict[str, Any]] = []
            if pool is not None:
                routing_meta["requested_model"] = requested_model
                conv_key = (
                    conversation_key(chat_request.messages)
                    if is_sticky_pool_name(requested_model)
                    else None
                )
                counts = rpd_counts(store.records, pool.members)
                tried: frozenset[str] = frozenset()
                decision: Decision | None = None
                selected = False
                while True:
                    candidate = choose_member(
                        pool, limiter, counts, exclude=tried, cooling=cooling,
                        sticky=sticky, conv_key=conv_key,
                        sticky_name=requested_model,
                    )
                    if candidate is None:
                        break
                    decision = limiter.admit(candidate, estimated_input)
                    if decision.allowed:
                        resolved_model = candidate
                        selected = True
                        break
                    attempts.append({
                        "model": candidate,
                        "reason": decision.reason,
                        "retry_after": decision.retry_after,
                        "permanent": decision.permanent,
                    })
                    tried = tried | {candidate}
                if not selected:
                    # A member that refused on size can never admit this
                    # request; only a retryable wall is worth reporting as a
                    # wait. If every member refused on size, waiting is a dead
                    # end and the Client must be told to shrink the prompt.
                    if attempts and all(a["permanent"] for a in attempts):
                        ceiling = max(
                            (limiter.ceiling(a["model"]) or 0) for a in attempts
                        )
                        payload = _request_too_large_error(
                            estimated_input, ceiling, requested_model
                        )
                        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                        routing_meta["pool_attempts"] = attempts
                        await record_failure(
                            request,
                            chat_request,
                            413,
                            raw,
                            0,
                            source="local",
                            dimension="tpm",
                            estimated_input_tokens=estimated_input,
                            meta_extra=routing_meta,
                        )
                        return JSONResponse(payload, status_code=413)
                    # Every member is behind a local wall. Report the shortest
                    # wait: that is the earliest moment at least one member can
                    # admit, so the Client's retry has somewhere to land. The
                    # longest wait would idle until the slowest member clears.
                    retry_after = min(
                        (a["retry_after"] for a in attempts if not a["permanent"]),
                        default=60,
                    )
                    reason = next(
                        (a["reason"] for a in reversed(attempts) if not a["permanent"]),
                        "rpm",
                    )
                    payload = _rate_limit_error(
                        Decision(False, reason, retry_after, None)
                    )
                    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    routing_meta["pool_attempts"] = attempts
                    await record_failure(
                        request,
                        chat_request,
                        429,
                        raw,
                        0,
                        source="local",
                        dimension=reason,
                        retry_after=retry_after,
                        estimated_input_tokens=estimated_input,
                        meta_extra=routing_meta,
                    )
                    return JSONResponse(
                        payload,
                        status_code=429,
                        headers={"retry-after": str(retry_after)},
                    )
                # `selected` guarantees a member was admitted, so the chosen
                # model is a real name (not the virtual `pool:` name).
                assert resolved_model is not None and selected
                chosen_model: str = resolved_model
                routing_meta["resolved_model"] = chosen_model
                if attempts:
                    routing_meta["pool_attempts"] = attempts
                # Forward the chosen real model, not the virtual name.
                body = rewrite_model(body, chosen_model)
            else:
                decision = limiter.admit(requested_model, estimated_input)
                if not decision.allowed:
                    if decision.permanent:
                        # No window can fit this prompt: report a size error
                        # rather than a retryable 429 the Client will chase.
                        payload = _request_too_large_error(
                            estimated_input,
                            decision.limit.tpm if decision.limit else 0,
                            requested_model,
                        )
                        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                        await record_failure(
                            request,
                            chat_request,
                            413,
                            raw,
                            0,
                            source="local",
                            dimension="tpm",
                            estimated_input_tokens=estimated_input,
                        )
                        return JSONResponse(payload, status_code=413)
                    payload = _rate_limit_error(decision)
                    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    await record_failure(
                        request,
                        chat_request,
                        429,
                        raw,
                        0,
                        source="local",
                        dimension=decision.reason,
                        retry_after=decision.retry_after,
                        estimated_input_tokens=estimated_input,
                    )
                    return JSONResponse(
                        payload,
                        status_code=429,
                        headers={"retry-after": str(decision.retry_after)},
                    )

        # Google's OpenAI-compatible streaming endpoint only returns a
        # thought signature, not the thought text. For the Gemini instance we
        # convert such requests into a non-streaming call with a
        # thinking_config, then replay the completion as SSE with
        # reasoning_content deltas. Requests that explicitly set
        # reasoning_effort="none" are left as ordinary streams.
        thinking_replay = False
        repair_tools = config.dedupe_tool_arguments and chat_request is not None
        replay_thinking = (
            config.gemini_thinking and chat_request is not None and chat_request.stream
        )
        if repair_tools or replay_thinking:
            try:
                decoded = json.loads(body)
            except ValueError:
                decoded = None
            if isinstance(decoded, dict):
                changed = False
                if repair_tools and dedupe_tool_call_arguments(decoded):
                    changed = True
                if replay_thinking and inject_thinking(decoded):
                    changed = True
                    thinking_replay = True
                if changed:
                    body = json.dumps(decoded, ensure_ascii=False).encode("utf-8")

        wait_model = (
            chat_request.model
            if chat_request is not None and chat_request.model
            else "?"
        )
        wait_resolved = routing_meta.get("resolved_model")
        if wait_resolved and wait_resolved != wait_model:
            wait_model = f"{wait_model}->{wait_resolved}"
        wait_parts = [wait_model]
        if estimated_input is not None:
            wait_parts.append(f"est={estimated_input:,}")
        if thinking_replay:
            wait_parts.append("replay")
        wait_label = " ".join(wait_parts)

        # ---- interruption support --------------------------------------
        # Register before the first blocking Upstream call so the GUI can see
        # this Request and stop it. `task.cancel()` is the only primitive that
        # reaches an in-flight `httpx` send, so that is what Stop uses; the
        # blocking awaits below turn it into Records before re-raising.
        current = asyncio.current_task()
        assert current is not None
        entry = registry.register(
            current,
            {
                "model": wait_model,
                "stage": "starting",
                "stream": chat_request.stream if chat_request is not None else False,
                "estimated_input_tokens": estimated_input,
            },
            counter=counter,
        )
        watcher: asyncio.Task[None] | None = None

        def _cleanup(_task: asyncio.Task[Any]) -> None:
            # A done callback runs on every exit path (return, error, cancel),
            # so the GUI never keeps a stale entry after the request ended.
            entry.done = True
            if watcher is not None and not watcher.done():
                watcher.cancel()
            registry.unregister(entry.id)

        def _interrupted_payload(stopped_by: str) -> dict[str, Any]:
            cause = (
                "via the GUI Stop button"
                if stopped_by == "manual"
                else "because the Client disconnected"
            )
            return {
                "error": {
                    "message": (
                        f"DSServer request interrupted {cause}. The request had "
                        "already reached the Upstream, so it still counts toward RPD."
                    ),
                    "type": "interrupted_request_error",
                    "code": "request_interrupted",
                    "interrupted_by": stopped_by,
                }
            }

        async def record_interrupted() -> None:
            """Leave a failure Record and a visible marker in the conversation."""
            reason = entry.stop_reason or "manual"
            latency = int((time.monotonic() - entry.started) * 1000)
            resolved = routing_meta.get("resolved_model") or (
                chat_request.model if chat_request is not None else None
            )
            payload = _interrupted_payload(reason)
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            # Google received this request before we cut the answer short, so
            # mark it `reached_upstream`: pool.py counts it toward RPD even
            # though 499 is not a normal chargeable status (ADR 0011).
            await record_failure(
                request,
                chat_request,
                INTERRUPTED_STATUS,
                raw,
                latency,
                source="upstream",
                estimated_input_tokens=estimated_input,
                meta_extra={
                    **routing_meta,
                    "resolved_model": resolved,
                    "interrupted": True,
                    "interrupted_by": reason,
                    "reached_upstream": True,
                },
            )
            if chat_request is not None:
                # Failure Records never render into conversation markdown.
                # This companion chat Record puts an unmistakable line in the
                # session the owner reads; `rpd_exempt` avoids double counting.
                actor = "the user (GUI Stop)" if reason == "manual" else "the Client disconnect"
                marker = build_exchange(
                    CHAT_KIND,
                    build_client_info(request.headers, config.header_whitelist),
                    chat_request.to_request_dict(request.url.path),
                    build_chat_response(
                        INTERRUPTED_STATUS,
                        None,
                        "interrupt",
                        {
                            "role": "assistant",
                            "content": f"⚠️ Request interrupted by {actor}.",
                        },
                    ),
                    {
                        "latency_ms": latency,
                        "upstream": upstream_host,
                        "interrupted": True,
                        "rpd_exempt": True,
                        **routing_meta,
                    },
                )
                await persist(marker.to_dict(), markdown=True)
            print(
                f"[interrupted] {resolved or '?'} | by={reason} | {latency}ms | "
                "request reached upstream, RPD still counts",
                flush=True,
            )

        async def interruptible(awaitable: Awaitable[Any], stage: str) -> Any:
            """Await one Upstream phase, recording a Stop if it is cancelled."""
            entry.meta["stage"] = stage
            try:
                return await awaitable
            except asyncio.CancelledError:
                # `shield` keeps both Records from being cancelled halfway
                # through the write lock while this task is unwinding.
                await asyncio.shield(record_interrupted())
                raise

        async def watch_disconnect() -> None:
            """Treat a hung-up Client as a Stop, without polling a fast request."""
            await asyncio.sleep(DISCONNECT_GRACE_SECONDS)
            while not entry.done:
                try:
                    gone = await request.is_disconnected()
                except (RuntimeError, OSError):
                    return
                if gone:
                    registry.cancel(entry.id, reason="client")
                    return
                await asyncio.sleep(DISCONNECT_POLL_SECONDS)

        if enable_disconnect_watch:
            watcher = asyncio.create_task(watch_disconnect())
        current.add_done_callback(_cleanup)

        started = time.perf_counter()
        latency_ms = lambda: int((time.perf_counter() - started) * 1000)
        upstream_request = client.build_request(
            request.method,
            target,
            headers=_forward_request_headers(request.headers),
            content=body,
        )
        # A transport error (RemoteProtocolError, ConnectError, ReadError, any
        # TimeoutException) means no HTTP response ever landed. Left uncaught it
        # escapes to uvicorn: the Client sees a bare 500, nothing reaches the
        # Facts Store, and ADR 0011's Cooldown never fires. Catch it here — and
        # only `httpx.TransportError`, so a bug in the Bridge still surfaces.
        transport_error: httpx.TransportError | None = None
        upstream_response: httpx.Response | None = None
        async with _upstream_heartbeat(wait_label):
            try:
                upstream_response = await interruptible(
                    client.send(upstream_request, stream=True), "waiting_headers"
                )
            except httpx.TransportError as error:
                transport_error = error

        if transport_error is not None:
            # A timeout is "the Upstream owes us an answer"; anything else is
            # "the connection broke". Both indict the model's endpoint, so both
            # cool the member that was about to answer (ADR 0011).
            status = 504 if isinstance(transport_error, httpx.TimeoutException) else 502
            payload = _transport_error(transport_error)
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            cool_down(
                routing_meta.get("resolved_model")
                or (chat_request.model if chat_request is not None else None),
                status,
            )
            await record_failure(
                request,
                chat_request,
                status,
                raw,
                latency_ms(),
                source="upstream",
                estimated_input_tokens=estimated_input,
                # No HTTP response landed, so Google could not charge RPD;
                # rpd_counts must exclude this Record (ADR 0011).
                meta_extra={**routing_meta, "transport_error": True},
            )
            return JSONResponse(payload, status_code=status)

        assert upstream_response is not None
        status = upstream_response.status_code

        if thinking_replay and 200 <= status < 300:
            async with _upstream_heartbeat(wait_label, since=started):
                raw = await interruptible(_read_raw(upstream_response), "reading_body")
            headers = {
                name: value
                for name, value in _forward_response_headers(upstream_response.headers).items()
                if name.lower() not in {"content-type", "content-length"}
            }
            elapsed = latency_ms()
            try:
                chunks, result = completion_to_sse(raw)
            except (ValueError, TypeError):
                await record_other(request, status, elapsed)
                return Response(content=raw, status_code=status, headers=headers)
            # Thinking replay is a non-streaming upstream call: the whole answer
            # arrives at once, then we synthesise SSE deltas. There are no live
            # tokens to watch during the wait, so fill the preview from the
            # parsed result — the viewer still shows what came back.
            entry.meta["stage"] = "replay"
            if result.reasoning_content:
                entry.feed_delta("reasoning", result.reasoning_content)
            if result.content:
                entry.feed_delta("content", result.content)
            if chat_request is None:  # pragma: no cover - guarded by thinking_replay
                return Response(content=raw, status_code=status, headers=headers)
            message: dict[str, Any] = {"role": "assistant", "content": result.content}
            if result.reasoning_content:
                message["reasoning_content"] = result.reasoning_content
            if result.tool_calls:
                message["tool_calls"] = result.tool_calls
            record = build_exchange(
                CHAT_KIND,
                build_client_info(request.headers, config.header_whitelist),
                chat_request.to_request_dict(request.url.path),
                build_chat_response(status, result.usage, result.finish_reason, message),
                {
                    "latency_ms": elapsed,
                    "upstream": upstream_host,
                    "estimated_input_tokens": estimated_input,
                    "thinking_replay": True,
                    **routing_meta,
                },
                raw_sse=result.raw_sse if config.keep_raw_sse else None,
            )
            await persist(record.to_dict(), markdown=True)
            return StreamingResponse(
                iter(chunks),
                status_code=status,
                headers=headers,
                media_type="text/event-stream",
            )

        if chat_request is not None and 200 <= status < 300 and not chat_request.stream:
            raw = await interruptible(_read_raw(upstream_response), "reading_body")
            headers = _forward_response_headers(upstream_response.headers)
            elapsed = latency_ms()
            try:
                message, usage, finish_reason = parse_chat_response(raw)
            except (ValueError, TypeError):
                await record_other(request, status, elapsed)
                return Response(content=raw, status_code=status, headers=headers)
            record = build_exchange(
                CHAT_KIND,
                build_client_info(request.headers, config.header_whitelist),
                chat_request.to_request_dict(request.url.path),
                build_chat_response(status, usage, finish_reason, message),
                {
                    "latency_ms": elapsed,
                    "upstream": upstream_host,
                    "estimated_input_tokens": estimated_input,
                    **routing_meta,
                },
            )
            await persist(record.to_dict(), markdown=True)
            return Response(content=raw, status_code=status, headers=headers)

        if chat_request is not None and 200 <= status < 300 and chat_request.stream:
            client_info = build_client_info(request.headers, config.header_whitelist)
            request_dict = chat_request.to_request_dict(request.url.path)
            response_headers = _forward_response_headers(upstream_response.headers)

            async def on_complete(result: StreamResult) -> None:
                message: dict[str, Any] = {"role": "assistant", "content": result.content}
                if result.reasoning_content:
                    message["reasoning_content"] = result.reasoning_content
                if result.tool_calls:
                    message["tool_calls"] = result.tool_calls
                record = build_exchange(
                    CHAT_KIND,
                    client_info,
                    request_dict,
                    build_chat_response(status, result.usage, result.finish_reason, message),
                    {
                        "latency_ms": latency_ms(),
                        "upstream": upstream_host,
                        "estimated_input_tokens": estimated_input,
                        **routing_meta,
                    },
                    raw_sse=result.raw_sse if config.keep_raw_sse else None,
                )
                await persist(record.to_dict(), markdown=True)

            def on_delta(kind: str, text: str) -> None:
                entry.meta["stage"] = "streaming"
                entry.feed_delta(kind, text)

            return StreamingResponse(
                tee_sse(upstream_response, on_complete, on_delta=on_delta),
                status_code=status,
                headers=response_headers,
            )

        if chat_request is not None and not (200 <= status < 300):
            raw = await interruptible(_read_raw(upstream_response), "reading_body")
            headers = _forward_response_headers(upstream_response.headers)
            # Cool the model that actually answered: for a Pool that is the
            # resolved member, not the virtual name the Client asked for.
            cool_down(routing_meta.get("resolved_model") or chat_request.model, status)
            await record_failure(
                request,
                chat_request,
                status,
                raw,
                latency_ms(),
                source="upstream",
                estimated_input_tokens=estimated_input,
                meta_extra=routing_meta,
            )
            return Response(content=raw, status_code=status, headers=headers)

        await record_other(request, status, latency_ms())
        return _passthrough(upstream_response)

    return app
