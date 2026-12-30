"""Repair JSON text in tool_call arguments that Google's endpoint rejects.

WorkBuddy occasionally serialises a function call's arguments with a repeated
object key (observed on the ``Agent`` call: two ``"description"`` entries).
Ordinary JSON parsers keep the last value, but Gemini's OpenAI-compatible
endpoint answers the whole request with ``400 INVALID_ARGUMENT: Request
contains an invalid argument.`` — a bare message that names neither the call
nor the key.

``dedupe_tool_call_arguments`` walks assistant ``tool_calls[*].function.arguments``
and reserialises only the strings that actually repeat a key, keeping the last
value (the ``JSON.parse`` convention). Calls without duplicates are left
byte-for-byte untouched.
"""

from __future__ import annotations

import json
from typing import Any


def _parse_with_duplicate_flag(text: str) -> tuple[Any, bool]:
    duplicated = False

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicated
        result: dict[str, Any] = {}
        seen: set[str] = set()
        for key, value in pairs:
            if key in seen:
                duplicated = True
            seen.add(key)
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=hook)
    return value, duplicated


def dedupe_tool_call_arguments(payload: dict[str, Any]) -> bool:
    """Rewrite argument strings that repeat a key inside their JSON object.

    Returns True when ``payload`` was modified. Malformed argument strings are
    left alone: the Upstream owns that error.
    """
    changed = False
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, dict):
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                continue
            try:
                value, duplicated = _parse_with_duplicate_flag(arguments)
            except ValueError:
                continue
            if not duplicated:
                continue
            function["arguments"] = json.dumps(
                value, ensure_ascii=False, separators=(",", ":")
            )
            changed = True
    return changed
