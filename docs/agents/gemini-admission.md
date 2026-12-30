# Gemini admission diagnostics

Use this when a request through the Gemini Bridge (8788) is rejected with a
local 429, or when the local Token Estimate looks far below Google's Usage.

The image bytes are not the problem: the Bridge forwards the request body
unchanged and the Upstream's `prompt_tokens` is authoritative. Check the local
accounting first (ADR 0009).

## Recompute one exchange

From the repo root:

```bash
.venv/Scripts/python.exe -c "
import json,pathlib
from tokenizers import Tokenizer
from dsserver.tokens import count_request, count_messages
class C:
    def __init__(s,t): s.t=t
    def count(s,x): return len(s.t.encode(x,add_special_tokens=False).ids)
c=C(Tokenizer.from_file('data-gemini/tokenizers/deepseek_v4/tokenizer.json'))
recs=[json.loads(l) for l in pathlib.Path('data-gemini/exchanges.jsonl').read_text(encoding='utf-8').splitlines()]
r=recs[179]; req=r['request']
print('old',count_messages(req['messages'],c),'new',count_request(req['messages'],c,req.get('tools')),'google',r['response']['usage']['prompt_tokens'])"
```

For the recorded 2026-11-28 screenshot exchange the numbers are
`old 114572 / new 142743 / google 148865`: the gap drops from ~34K to ~6K once
tool definitions and a bounded allowance per Image Part are counted. Treat
those numbers as a worked example, not an assertion for other records.

`old` uses `count_messages()` (text only); `new` uses `count_request()` (text +
function-call arguments + tool definitions + `IMAGE_PART_TOKEN_ESTIMATE` per
Image Part). A large `new` vs `google` gap means the local estimate is still
blind to part of the request; a small gap means the failure is elsewhere.

### The echoed `reasoning` field is not charged

WorkBuddy echoes earlier turns' `reasoning_content` back as a `reasoning` field
on assistant messages. Do **not** count it in the estimate. Evidence: record
179 (2026-11-27T23:38:55Z) carried 12,146 tokens of reasoning, yet the gap
between `count_request()` and Google's Usage was only 6,122 — counting it
would systematically over-estimate and reject requests the real ceiling would
admit. Function-call arguments, by contrast, are charged and are counted.

A remaining ~4-9% gap is tokenizer / chat-template drift. The console chat
line prints `est=` and `gap=` so it can be watched without recomputing by hand.

## Failure records

Filter `data-gemini/exchanges.jsonl` for `kind == "failure"`. The relevant
fields are `retry_after` and `estimated_input_tokens`. A retry that still gets
429 before the reported `retry_after` elapsed means the wait was computed from
the oldest event's expiry instead of the rolling window's actual admissibility
(issue 02 in `.scratch/gemini-multimodal/`).

## Reading a Pool-level 429

A `[failure] pool:<name>` line does **not** mean the Pool was rate limited. The
Pool is a virtual name and has no bucket of its own; the request was rejected
because every member hit its own per-model wall (ADR 0010). The line names the
requested model only because that is what the Record's `request.model` holds.

The member breakdown is printed as `blocked=<model>:<dim>/<wait>s,...` and also
persisted in `meta.pool_attempts`. `retry_after` is the **shortest** of those
waits: it is the earliest moment at least one member can admit, so a retry
after it lands somewhere. Do not wait for the largest number — that is the
slowest member, and every other member is already open by then.

If Pool-level 429s appear while `source=upstream` quota errors do not, the local
ceiling is the binding wall and the configured `tpm` is what to revisit — not
Google's quota.

## Reading a `[sticky]` line

A `sticky-pool:<name>` request prints
`[sticky] HH:MM:SS <model> | conv=<key8> | new|reused|drift`. `new` means the
Conversation had no binding yet and balanced normally; `reused` means it kept
the member that last answered it; `drift` means the preferred member was cooling
or behind a local wall, so a sibling answered and the binding followed it
(ADR 0013). The same value is persisted in `meta.sticky` on the chat Record, so
a run can be audited without the console. A `[sticky]` line missing while the
Client asked for `sticky-pool:` means no successful chat Record exists yet for
that Conversation key.

## Reading a bare 400 `INVALID_ARGUMENT`

`400 INVALID_ARGUMENT: Request contains an invalid argument.` with no detail is
not a quota or size problem. Google's OpenAI-compatible endpoint rejects the
whole request when any assistant `tool_calls[*].function.arguments` string is
JSON with a **repeated object key** — WorkBuddy has produced this on `Agent`
calls (two `"description"` fields) after a model switch mid-conversation.

Set `dedupe_tool_arguments = true` on the Gemini instance
(`config-gemini.toml`, off by default for the transparent DeepSeek proxy):
`toolargs.py::dedupe_tool_call_arguments` reserialises only argument strings
containing a duplicate key, keeping the last value, and leaves all other
requests byte-for-byte untouched. On the DeepSeek instance the repair pass
does not run, so an empty 400 on 8787 still means another model wrote the
history.

## Reading a `[too-large]` 413

A `[too-large] ... status=413 | source=local | dim=tpm` line means the request
was refused on **size**, not on pacing: the estimated prompt on its own is
larger than the per-model `tpm`, so no window can ever admit it and every retry
is wasted. The Client receives `413` with `code=prompt_too_large` and **no**
`retry-after` header, and the body names the estimate, the ceiling and the only
real fix (compact the conversation). `Decision.permanent` carries this through
from `RateLimiter.admit`; the Pool path reports it only when *every* member
refused on size.

Do not raise `tpm` to make one of these go away. The ceiling sits below Google's
published limit on purpose (see `config-gemini.toml`), and a prompt this large
is already past what the quota can serve: Google counts ~7-8% more than the
local estimate, so a 235K estimate is a 250K+ real prompt. Compact instead.

Before that, watch for the two console lines that announce the wall early:

- `[warn] ctx=…/150k (162%)` — the conversation passed 80% of the smart zone
  (`WARN_FRACTION`, shared with the markdown context block).
- `[danger] est=… vs ceiling=…` — the estimate is within 10%
  (`CONTEXT_DANGER_FRACTION`) of the ceiling; the next request is refused.

Live confirmation, without touching production: run a second instance on the
test port against a throwaway config whose `store_dir` has its own copy of
`tokenizers/`, and post one oversized body. The test server otherwise shares
`data/` with production (see `local-server.md`).
