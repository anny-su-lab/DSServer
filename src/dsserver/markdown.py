from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import Config
from .models import CHAT_KIND, FOLDER_KIND, RENAME_KIND, RENDER_NORMAL, SAVE_KIND
from .naming import unique_name
from .store import read_records

SECTION_LABELS = {
    "system": "Injected (system)",
    "user": "Human (user)",
    "assistant": "Assistant",
    "tool": "Tool",
}

IMAGE_PLACEHOLDER = "[图片]"

BEIJING_TZ = timezone(timedelta(hours=8))


def beijing_stamp(ts: str) -> str:
    """Filename timestamp ``YYYY-MM-DD_HHMM`` in Beijing time.

    Records carry UTC ISO timestamps. Filenames are for the owner, so slice
    nothing: convert to Beijing time and keep minutes. An unusable timestamp
    yields an empty prefix, matching the old missing-date behaviour.
    """
    text = str(ts).strip()
    if not text:
        return ""
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(BEIJING_TZ).strftime("%Y-%m-%d_%H%M")


def is_image_part(part: Any) -> bool:
    """Shared Image Part predicate for rendering and token accounting."""
    return isinstance(part, dict) and (
        part.get("type") == "image_url" or part.get("image_url") is not None
    )


def _has_image_part(content: list[Any]) -> bool:
    return any(is_image_part(part) for part in content)


def reply_text(content: Any) -> str:
    """Text to echo in a Save-only reply. Only image-bearing content changes."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if not _has_image_part(content):
            return ""
        texts = [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "\n".join(texts) if texts else IMAGE_PLACEHOLDER
    if is_image_part(content):
        return IMAGE_PLACEHOLDER
    return ""


def display_text(content: Any) -> str:
    """Human-visible text of a message, without image bytes.

    Content with no Image Parts keeps its historical signature so old logs
    replay into the same Conversations. Image Parts are opaque payload: for
    messages carrying them, only text parts contribute, and an image-only
    message gets a stable placeholder.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if not _has_image_part(content):
            return json.dumps(content, ensure_ascii=False, sort_keys=True)
        texts = [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "\n".join(texts) if texts else IMAGE_PLACEHOLDER
    if is_image_part(content):
        return IMAGE_PLACEHOLDER
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def _signature(message: dict[str, Any]) -> tuple[str, str]:
    return (str(message.get("role", "")), display_text(message.get("content")))


def _first_with_role(msgs: list[dict[str, Any]], role: str) -> dict[str, Any] | None:
    for message in msgs:
        if message.get("role") == role:
            return message
    return None


def _last_with_role(msgs: list[dict[str, Any]], role: str) -> dict[str, Any] | None:
    for message in reversed(msgs):
        if message.get("role") == role:
            return message
    return None


def conversation_key(msgs: list[dict[str, Any]]) -> str:
    system = _first_with_role(msgs, "system")
    user = _first_with_role(msgs, "user")
    basis = json.dumps(
        {
            "system": _signature(system) if system else None,
            "user": _signature(user) if user else None,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(basis.encode("utf-8")).hexdigest()


def _slug(text: str) -> str:
    slug = re.sub(r"[^\w]+", "-", text.lower()).strip("-_")
    return slug[:40].strip("-_")


TITLE_LIMIT = 60


def truncate_title(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) <= TITLE_LIMIT:
        return collapsed
    cut = collapsed[:TITLE_LIMIT]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.strip()


def _user_text(message: dict[str, Any] | None) -> str:
    return display_text(message.get("content")).strip() if message else ""


def _is_saved(record: dict[str, Any]) -> bool:
    # `meta.saved` is the pre-SAVE_KIND shape; kept so old log records replay unchanged.
    return record.get("kind") == SAVE_KIND or bool((record.get("meta") or {}).get("saved"))


def _default_title(msgs: list[dict[str, Any]], record: dict[str, Any]) -> str:
    if _is_saved(record):
        return truncate_title(_user_text(_last_with_role(msgs, "user"))) or "Conversation"
    text = _user_text(_first_with_role(msgs, "user"))
    if not text:
        return "Conversation"
    return text.splitlines()[0][:TITLE_LIMIT]


_WINDOWS_RESERVED_STEMS = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{n}" for n in range(1, 10)),
    *(f"LPT{n}" for n in range(1, 10)),
}


def sanitize_stem(name: str) -> str:
    text = re.sub(r'[\x00-\x1f<>:"/\\|?*]+', "-", name)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(". ")
    if text.upper() in _WINDOWS_RESERVED_STEMS:
        text = f"name{text}"
    return text[:80].strip(". ") or "conversation"


def _unique_filename(stem: str, used_names: set[str]) -> str:
    candidate = unique_name(f"{stem}.md", lambda name: name.lower() in used_names)
    used_names.add(candidate.lower())
    return candidate


@dataclass
class Turn:
    new_messages: list[dict[str, Any]]
    response_message: dict[str, Any]
    ts: str
    model: str | None
    usage: dict[str, Any] | None
    latency_ms: int | None
    finish_reason: str | None


@dataclass
class Conversation:
    key: str
    filename: str
    title: str
    date: str
    stamp: str
    model: str | None
    branch: int = 0
    name: str | None = None
    name_ts: str = ""
    name_order: int = 0
    history: list[tuple[str, str]] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    record_ids: list[str] = field(default_factory=list)


def _new_conversation(
    key: str,
    msgs: list[dict[str, Any]],
    record: dict[str, Any],
    used_names: set[str],
    branch: int,
) -> Conversation:
    stamp = beijing_stamp(str(record.get("ts", "")))
    date = stamp[:10]
    title = _default_title(msgs, record)
    slug = _slug(title)
    stem = f"{stamp}-{slug or key[:8]}"
    if branch > 0 and not _is_saved(record):
        stem = f"{stem}-b{branch + 1}"
    return Conversation(
        key=key,
        filename=_unique_filename(stem, used_names),
        title=title,
        date=date,
        stamp=stamp,
        model=(record.get("request") or {}).get("model"),
        branch=branch,
    )


class ConversationIndex:
    def __init__(self) -> None:
        self._states: dict[str, list[Conversation]] = {}
        self._order: list[Conversation] = []
        self._used_names: set[str] = set()
        self._seq = 0
        self._folders: dict[str, dict[str, Any]] = {}
        self._folder_order: list[str] = []
        self._assignments: dict[tuple[str, int], tuple[str, int]] = {}
        self._renders: dict[str, tuple[str, int]] = {}

    @property
    def conversations(self) -> list[Conversation]:
        return list(self._order)

    def get(self, key: str, branch: int = 0) -> Conversation | None:
        branches = self._states.get(key)
        if branches is None or branch < 0 or branch >= len(branches):
            return None
        return branches[branch]

    def has_folder(self, folder: str) -> bool:
        if not folder:
            return True
        entry = self._folders.get(folder)
        return entry is not None and not entry.get("deleted")

    def folders(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for folder_id in self._folder_order:
            entry = self._folders.get(folder_id)
            if entry is None or entry.get("deleted"):
                continue
            result.append(
                {
                    "id": folder_id,
                    "name": entry["name"],
                    "parent": self._live_parent(entry.get("parent") or ""),
                    "render": self._render_for_folder(folder_id),
                }
            )
        return result

    def folder_of(self, conversation: Conversation) -> str:
        assignment = self._assignments.get((conversation.key, conversation.branch))
        if assignment is None:
            return ""
        return self._live_parent(assignment[0])

    def render_mode_of(self, conversation: Conversation) -> str:
        return self._render_for_folder(self.folder_of(conversation))

    def _render_for_folder(self, folder: str) -> str:
        seen: set[str] = set()
        while folder and folder not in seen:
            seen.add(folder)
            mode = self._renders.get(folder)
            if mode is not None:
                return mode[0]
            entry = self._folders.get(folder)
            if entry is None:
                break
            folder = self._live_parent(entry.get("parent") or "")
        return RENDER_NORMAL

    def _live_parent(self, parent: str) -> str:
        seen: set[str] = set()
        current = parent
        while current and current not in seen:
            seen.add(current)
            entry = self._folders.get(current)
            if entry is None:
                return ""
            if not entry.get("deleted"):
                return current
            current = entry.get("parent") or ""
        return ""

    def name_in_use(self, name: str, conversation: Conversation) -> bool:
        candidate = f"{sanitize_stem(name)}.md".lower()
        return any(
            other is not conversation and other.filename.lower() == candidate
            for other in self._order
        )

    @classmethod
    def from_records(cls, records: list[dict[str, Any]]) -> "ConversationIndex":
        index = cls()
        for record in records:
            index.apply(record)
        return index

    def apply(self, record: dict[str, Any]) -> Conversation | None:
        self._seq += 1
        kind = record.get("kind")
        if kind == RENAME_KIND:
            return self._apply_rename(record, self._seq)
        if kind == FOLDER_KIND:
            self._apply_folder(record, self._seq)
            return None
        if kind not in (CHAT_KIND, SAVE_KIND):
            return None
        request = record.get("request") or {}
        msgs = request.get("messages") or []
        if not msgs:
            return None
        signatures = [_signature(message) for message in msgs]
        key = conversation_key(msgs)
        response_message = (record.get("response") or {}).get("message") or {}

        branches = self._states.setdefault(key, [])
        conversation: Conversation | None = None
        new_messages: list[dict[str, Any]] = msgs
        for candidate in reversed(branches):
            history = candidate.history
            if len(signatures) >= len(history) and signatures[: len(history)] == history:
                conversation = candidate
                new_messages = msgs[len(history) :]
                break

        if conversation is None:
            conversation = _new_conversation(key, msgs, record, self._used_names, len(branches))
            branches.append(conversation)
            self._order.append(conversation)
            new_messages = msgs

        conversation.turns.append(
            Turn(
                new_messages=new_messages,
                response_message=response_message,
                ts=str(record.get("ts", "")),
                model=request.get("model"),
                usage=(record.get("response") or {}).get("usage"),
                latency_ms=(record.get("meta") or {}).get("latency_ms"),
                finish_reason=(record.get("response") or {}).get("finish_reason"),
            )
        )
        conversation.history = signatures + [_signature(response_message)]
        if conversation.name is None and _is_saved(record):
            self._retitle(conversation, msgs, record)
        record_id = record.get("id")
        if isinstance(record_id, str):
            conversation.record_ids.append(record_id)
        return conversation

    def _retitle(
        self, conversation: Conversation, msgs: list[dict[str, Any]], record: dict[str, Any]
    ) -> None:
        title = _default_title(msgs, record)
        if title == conversation.title:
            return
        stem = f"{conversation.stamp}-{_slug(title) or conversation.key[:8]}"
        self._used_names.discard(conversation.filename.lower())
        conversation.title = title
        conversation.filename = _unique_filename(stem, self._used_names)

    def _apply_rename(self, record: dict[str, Any], order: int) -> Conversation | None:
        key = record.get("key")
        if not isinstance(key, str):
            return None
        name = record.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        try:
            branch = int(record.get("branch", 0) or 0)
        except (TypeError, ValueError):
            return None
        conversation = self.get(key, branch)
        if conversation is None:
            return None
        ts = str(record.get("ts", ""))
        if conversation.name is not None and (ts, order) < (
            conversation.name_ts,
            conversation.name_order,
        ):
            return conversation
        self._used_names.discard(conversation.filename.lower())
        conversation.filename = _unique_filename(sanitize_stem(name), self._used_names)
        conversation.name = name.strip()
        conversation.name_ts = ts
        conversation.name_order = order
        record_id = record.get("id")
        if isinstance(record_id, str):
            conversation.record_ids.append(record_id)
        return conversation

    def _apply_folder(self, record: dict[str, Any], order: int) -> None:
        op = record.get("op")
        folder = record.get("folder")
        if not isinstance(folder, str):
            return
        if op == "create":
            name = record.get("name")
            if not isinstance(name, str) or not name.strip() or folder in self._folders:
                return
            parent = record.get("parent")
            self._folders[folder] = {
                "id": folder,
                "name": name.strip(),
                "parent": parent if isinstance(parent, str) else "",
                "deleted": False,
            }
            self._folder_order.append(folder)
            return
        if op == "assign":
            key = record.get("key")
            if not isinstance(key, str):
                return
            try:
                branch = int(record.get("branch", 0) or 0)
            except (TypeError, ValueError):
                return
            conversation = self.get(key, branch)
            if conversation is None:
                return
            previous = self._assignments.get((key, branch))
            if previous is not None and previous[1] > order:
                return
            self._assignments[(key, branch)] = (folder, order)
            record_id = record.get("id")
            if isinstance(record_id, str):
                conversation.record_ids.append(record_id)
            return
        entry = self._folders.get(folder)
        if entry is None:
            return
        if op == "rename":
            name = record.get("name")
            if isinstance(name, str) and name.strip():
                entry["name"] = name.strip()
            return
        if op == "delete":
            entry["deleted"] = True
            return
        if op == "render":
            mode = record.get("mode")
            if not isinstance(mode, str):
                return
            previous = self._renders.get(folder)
            if previous is not None and previous[1] > order:
                return
            self._renders[folder] = (mode, order)
            return


def build_conversations(records: list[dict[str, Any]]) -> list[Conversation]:
    return ConversationIndex.from_records(records).conversations


def token_count(value: Any) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def smart_zone_limit_label(limit: int) -> str:
    if limit % 1000 == 0:
        return f"{limit // 1000}k"
    return f"{limit:,}"


def smart_zone_percent(value: Any, limit: int) -> int | None:
    if not isinstance(value, int) or limit <= 0:
        return None
    return round(value * 100 / limit)


WARN_FRACTION = 0.8


def _context_block(conversation: Conversation, smart_zone: int) -> list[str]:
    latest = None
    for turn in reversed(conversation.turns):
        usage = turn.usage or {}
        if usage.get("prompt_tokens") is not None or usage.get("total_tokens") is not None:
            latest = usage
            break
    if latest is None:
        return []

    prompt = latest.get("prompt_tokens")
    total = latest.get("total_tokens")
    percent = smart_zone_percent(prompt, smart_zone)
    limit_label = smart_zone_limit_label(smart_zone)

    flag = ""
    if percent is not None and percent >= WARN_FRACTION * 100:
        flag = " \u26a0\ufe0f"

    header = f"**Prompt token:  {token_count(prompt)} prompt"
    if percent is not None:
        header += f" ({percent}% of {limit_label})"
    header += f"**{flag}"

    lines = [header]
    if percent is not None:
        lines.append(f"> 最新一轮上下文已用 {percent}% 的 smart zone。")
    lines.append(f"Total token: {token_count(total)}")
    lines.append("")
    return lines


def render_conversation(conversation: Conversation, smart_zone: int = 150000) -> str:
    models = [model for model in dict.fromkeys(turn.model for turn in conversation.turns) if model]
    summary = f"_{conversation.date} · {len(conversation.turns)} turns"
    if models:
        summary += f" · {', '.join(models)}"
    summary += "_"

    lines: list[str] = [f"# {conversation.title}", "", summary, ""]
    lines.extend(_context_block(conversation, smart_zone))

    for index, turn in enumerate(conversation.turns, 1):
        header = f"## Turn {index} · {turn.ts}"
        if turn.model:
            header += f" · {turn.model}"
        usage = turn.usage or {}
        if usage.get("total_tokens") is not None:
            header += f" · {usage['total_tokens']} tokens"
        if turn.latency_ms is not None:
            header += f" · {turn.latency_ms} ms"
        lines.extend([header, ""])

        for message in turn.new_messages:
            role = str(message.get("role", ""))
            label = SECTION_LABELS.get(role, role or "Message")
            lines.extend([f"### {label}", ""])
            text = display_text(message.get("content"))
            if text:
                lines.extend(["```", text, "```"])
            lines.append("")

        response = turn.response_message
        lines.extend(["### Assistant", ""])
        reasoning = _content_text(response.get("reasoning_content"))
        if reasoning:
            lines.append("> reasoning:")
            lines.extend(f"> {line}" for line in reasoning.splitlines())
            lines.append("")
        content = _content_text(response.get("content"))
        if content:
            lines.extend(["```", content, "```"])
        if response.get("tool_calls"):
            lines.extend(["", "tool_calls:", "```json"])
            lines.append(json.dumps(response["tool_calls"], ensure_ascii=False, indent=2))
            lines.append("```")
        lines.append("")

    return "\n".join(lines)


def render_index(conversations: list[Conversation]) -> str:
    lines = ["# Conversations", "", "| Date | Title | Turns |", "| --- | --- | --- |"]
    for conversation in sorted(conversations, key=lambda c: (c.date, c.filename), reverse=True):
        lines.append(
            f"| {conversation.date} | [{conversation.title}](conversations/{conversation.filename}) "
            f"| {len(conversation.turns)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_if_changed(path: Path, content: str) -> None:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def write_conversation(config: Config, conversation: Conversation) -> None:
    config.conversations_dir.mkdir(parents=True, exist_ok=True)
    target = config.conversations_dir / conversation.filename
    _write_if_changed(target, render_conversation(conversation, config.smart_zone_tokens))


def write_index(config: Config, conversations: list[Conversation]) -> None:
    _write_if_changed(config.index_path, render_index(conversations))


def write_conversations_dir(config: Config, conversations: list[Conversation]) -> set[str]:
    config.conversations_dir.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    for conversation in conversations:
        write_conversation(config, conversation)
        written.add(conversation.filename)
    for existing in config.conversations_dir.glob("*.md"):
        if existing.name not in written:
            existing.unlink()
    return written


def _write(config: Config, conversations: list[Conversation]) -> int:
    write_conversations_dir(config, conversations)
    write_index(config, conversations)
    return len(conversations)


def write_markdown(config: Config, records: list[dict[str, Any]]) -> int:
    return _write(config, build_conversations(records))


def render_all(config: Config) -> int:
    return write_markdown(config, read_records(config.log_path))
