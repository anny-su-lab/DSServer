# Gemini OpenAI-compatible endpoint: thinking behaviour

Measured against `https://generativelanguage.googleapis.com/v1beta/openai`
through the Bridge on 2026-11-27. Kept here so a future agent does not have to
re-run a dozen live calls (some of which hit 503/timeout) to rediscover it.

## What the endpoint actually does

- **Streaming (`stream: true`) returns no thought text.** A delta carries
  `content`, `role`, and finally `extra_content.google.thought_signature` —
  the signature is an opaque token for the *next* tool round-trip, not
  readable reasoning. There is no `reasoning_content` field and no
  `<thought>` block, regardless of `reasoning_effort` or `thinking_config`.
- **Non-streaming with a `thinking_config` is the only way to get the text.**
  With `extra_body.google.thinking_config.include_thoughts = true`, the reply's
  `content` starts with `<thought>...</thought>` and the visible answer
  follows. The thought is *inline in `content`*, not a separate field.
- **`include_thoughts` alone is not enough.** When `thinking_config` was sent
  with only `include_thoughts: true` and no level, the reply had no
  `<thought>` block. A `thinking_level` must be present as well.
- **`reasoning_effort` and `thinking_config` are mutually exclusive.** Sending
  both returns `400 Expected one of either reasoning_effort or custom
  thinking_config; found both.` The Bridge therefore maps the effort to a
  level and drops the effort.
- **Nesting matters.** The accepted shape is
  `extra_body.google.thinking_config`. Top-level `thinking_config` and
  `google.thinking_config` are rejected.

## Effort → level mapping

| `reasoning_effort` | `thinking_level` sent | Note |
| --- | --- | --- |
| `minimal` | `low` | `minimal` is not universal across models |
| `low` | `low` | |
| `medium` | `medium` | |
| `high` | `high` | |
| `xhigh` | `xhigh` on `gemini-4-hydrogen` / `gemini-4-helium`, else `high` | only those models accept it |
| `none` | *not converted* | passed through; some models (3-flash-preview, 4-hydrogen) accept it, 3.5-flash-lite returns 400 — a model difference, not a Bridge bug |
| absent | *not converted* | native stream; the default session must not pay conversion latency or a downgraded level |

## Tool calls

A non-streaming tool call carries its signature on
`tool_calls[i].extra_content.google.thought_signature`. The Bridge keeps that
field on the replayed `tool_calls` delta and adds `index`, so the Client's
next turn can echo the signature back. Verified over two turns: turn 1 emits
the signed call, turn 2 returns the tool result normally.

## Why the Bridge converts instead of the Client

See ADR 0008. Short version: the Client is closed, cannot be patched, and
renders thoughts only from `reasoning_content` deltas; the Bridge is the only
place that can turn the endpoint's non-streaming thought block into that
shape.
