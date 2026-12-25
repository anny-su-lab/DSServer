# DSServer — Agent Guide

## Conversation title

- Every new session/task in this workspace opens with a title beginning `💛🛰️`: `💛` is the status bit (unfinished), `🛰️` is the DSServer project marker.
- At the start of a session, rename it via `workbuddy_app_set_conversation_title` to `💛🛰️ <topic>` (12–30 characters, summarizing this session; do not copy the whole prompt).
- The status bit is manually controlled by the user (she may switch `💛` to `✅️` once satisfied); the model must not change it on its own. The hook checks only that the second emoji is `🛰️` (`~/.workbuddy/title_guard.py`, rules in `~/.workbuddy/title-guard-rules.json`).
- If the title guard fires, rename the title before replying.

## Read first

Orient yourself before starting work:

- Project overview and setup: `README.md`
- Domain vocabulary: `GLOSSARY.md`
- Decision history: `docs/adr/`
- Current feature work (specs + tickets): `.scratch/<feature>/`
- Baseline: run `git status` and `uv run python scripts/check.py` before changing
  code; surface a red baseline before building on it. If `uv` is not on PATH,
  use `.venv/Scripts/python.exe scripts/check.py` instead.
  When check.py exits nonzero in an agent session, read the section headers:
  a safe-delete refusal for pytest temp cleanup is a sandbox artifact, not a
  code failure.

## Local server

Before starting, restarting or stopping a dsserver process (8787/8788), or when
a Remote Client cannot reach the Bridge: read `docs/agents/local-server.md`.

Before changing thinking, streaming, or upstream request shape on the Gemini
Bridge (8788), read `docs/gemini-openai-thinking.md` and ADR 0008 — the
endpoint's streaming/non-streaming difference is not visible from the code.

Diagnosing a Gemini 429 or a token-estimate gap: see `docs/agents/gemini-admission.md`.

A WorkBuddy model shows "thinking off" or reverts to off after switching models
while the Bridge looks healthy: see `docs/agents/workbuddy-thinking-toggle.md`.
The cause is usually a stale client snapshot, not the Bridge — do not send paid
upstream test requests to investigate.

## Agent skills

### Issue tracker

Issues and specs live as local markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical triage roles map to identically-named labels. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
