"""Bridge-side thought support for Google's OpenAI-compatible endpoint.

Google's `/v1beta/openai/chat/completions` only emits thought text when
`extra_body.google.thinking_config.include_thoughts` is set, and it emits it as
`<thought>...</thought>` inside `content` -- never as a `reasoning_content`
delta.  Streaming responses carry only a `thought_signature`, so a streaming
client such as WorkBuddy has nothing to render.

This module provides the small transform used by the Gemini instance:
1. rewrite a streaming chat request into a non-streaming one with a
   `thinking_config` derived from the client's `reasoning_effort`;
2. replay the non-streaming completion as SSE, splitting `<thought>` blocks
   into `reasoning_content` deltas that OpenAI-style clients understand.
"""

from __future__ import annotations

import json
import time
from typing import Any

from .stream import StreamResult

THOUGHT_OPEN = "<thought>"
THOUGHT_CLOSE = "</thought>"

# Google's OpenAI compatibility maps reasoning_effort to thinking_level.
# "minimal" is not accepted by every Gemini model, so it is lowered to "low";
# "xhigh" is only valid for gemini-4-hydrogen / gemini-4-helium and is
# likewise lowered unless the model is known to support it.
_LEVEL_BY_EFFORT: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}
DEFAULT_LEVEL = "medium"


def thinking_level_for(effort: Any, model: Any = None) -> str:
    """Map an OpenAI reasoning effort to a Gemini thinking level."""
    if not isinstance(effort, str):
        return DEFAULT_LEVEL
    level = _LEVEL_BY_EFFORT.get(effort.strip().lower())
    if level is None:
        return DEFAULT_LEVEL
    if (
        level == "high"
        and effort.strip().lower() == "xhigh"
        and isinstance(model, str)
        and ("hydrogen" in model or "helium" in model)
    ):
        return "xhigh"
    return level


def inject_thinking(payload: dict[str, Any]) -> bool:
    """Add a thinking_config to a chat request and force non-streaming.

    `reasoning_effort` must be removed: Google rejects requests that carry
    both it and a custom `thinking_config`.  Returns False for requests with
    no explicit effort (the default session) or with thinking disabled
    ("none"); those are left as native streams.  Only a client that asked for
    a specific thinking strength pays the non-streaming latency.
    """
    effort = payload.get("reasoning_effort")
    if not isinstance(effort, str) or not effort.strip():
        return False
    if effort.strip().lower() == "none":
        return False

    level = thinking_level_for(effort, payload.get("model"))
    extra_body = payload.get("extra_body")
    if not isinstance(extra_body, dict):
        extra_body = {}
        payload["extra_body"] = extra_body
    google = extra_body.get("google")
    if not isinstance(google, dict):
        google = {}
        extra_body["google"] = google
    thinking_config = google.get("thinking_config")
    if not isinstance(thinking_config, dict):
        thinking_config = {}
        google["thinking_config"] = thinking_config
    thinking_config["include_thoughts"] = True
    thinking_config["thinking_level"] = level
    payload.pop("reasoning_effort", None)
    payload["stream"] = False
    return True


def split_thought(content: str) -> tuple[str, str]:
    """Split `<thought>` blocks out of content into (reasoning, clean)."""
    reasoning_parts: list[str] = []
    clean_parts: list[str] = []
    rest = content
    while THOUGHT_OPEN in rest:
        start = rest.index(THOUGHT_OPEN)
        clean_parts.append(rest[:start])
        after = rest[start + len(THOUGHT_OPEN):]
        if THOUGHT_CLOSE in after:
            end = after.index(THOUGHT_CLOSE)
            reasoning_parts.append(after[:end])
            rest = after[end + len(THOUGHT_CLOSE):]
        else:
            reasoning_parts.append(after)
            rest = ""
            break
    clean_parts.append(rest)
    reasoning = "\n\n".join(part.strip() for part in reasoning_parts if part.strip())
    return reasoning, "".join(clean_parts)


def _sse_data(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def completion_to_sse(raw: bytes) -> tuple[list[bytes], StreamResult]:
    """Turn a non-streaming completion into SSE with reasoning_content deltas.

    Returns the byte chunks plus the accumulated result so the caller can
    persist the exchange using the same code path as a native stream.
    """
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("not a chat completion")

    choices = payload.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        message = {}

    reasoning, clean_content = split_thought(message.get("content") or "")
    tool_calls = message.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        tool_calls = []
    for index, tool_call in enumerate(tool_calls):
        if isinstance(tool_call, dict):
            tool_call.setdefault("index", index)
    finish_reason = choice.get("finish_reason") or "stop"
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None

    base = {
        "id": payload.get("id") or "thought",
        "object": "chat.completion.chunk",
        "created": payload.get("created") or int(time.time()),
        "model": payload.get("model") or "",
    }

    def delta_chunk(delta: dict[str, Any]) -> bytes:
        return _sse_data({
            **base,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        })

    chunks: list[bytes] = []
    if reasoning:
        chunks.append(delta_chunk({"role": "assistant", "reasoning_content": reasoning}))
        chunks.append(delta_chunk({"content": clean_content}))
    else:
        chunks.append(delta_chunk({"role": "assistant", "content": clean_content}))
    for tool_call in tool_calls:
        if isinstance(tool_call, dict):
            chunks.append(delta_chunk({"tool_calls": [tool_call]}))
    chunks.append(_sse_data({
        **base,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }))
    if usage is not None:
        chunks.append(_sse_data({**base, "choices": [], "usage": usage}))
    chunks.append(b"data: [DONE]\n\n")

    raw_sse = b"".join(chunks).decode("utf-8", "replace")
    result = StreamResult(
        content=clean_content,
        reasoning_content=reasoning,
        tool_calls=[call for call in tool_calls if isinstance(call, dict)],
        usage=usage,
        finish_reason=finish_reason,
        raw_sse=raw_sse,
    )
    return chunks, result
