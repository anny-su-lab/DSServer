# WorkBuddy thinking toggle does not stick

Use this when a model served through the Bridge (8788) shows "thinking off" in
the WorkBuddy model panel, refuses to turn on, or silently reverts to off after
switching models — **while the Bridge itself is healthy**.

This is almost never a Bridge problem. Check the Bridge first only to rule it
out, then go to the client cache.

## 1. Rule the Bridge out (free, no upstream call)

Read the exchange log instead of sending a test request. dapang and the Gemini
upstream are both billed per call.

```bash
cd C:/Users/Anny1/WorkBuddy/workspaces/DSServer
python3 -c "
import json
from collections import Counter
rows=[json.loads(l) for l in open('data-gemini/exchanges.jsonl',encoding='utf-8') if l.strip()]
pool=[x for x in rows if str((x.get('meta') or {}).get('requested_model','')).startswith('pool:')]
rp=[x for x in pool if (x.get('meta') or {}).get('thinking_replay')]
print('pool:', len(pool), 'with replay:', len(rp))
print('status:', dict(Counter((x.get('response') or {}).get('status') for x in rp)))"
```

If `pool + replay` is all `200`, the Bridge injected and replayed thinking
correctly. A recorded healthy baseline was 865/865 `200`, last success
2026-12-06 15:51. A later failure is therefore a client-side state problem.

Note: `data-gemini/exchanges.jsonl` records `thinking_replay` in `meta`, so
replay success is provable without spending a token.

## 2. Confirm what the client actually sent

The client log states the resolved decision per request:

```bash
grep -a "\[ModelConfig\]" C:/Users/Anny1/.workbuddy/logs/<date>/*.log | tail -20
```

- `thinking=on, effort=high` → the request **did** carry thinking. Any "off" in
  the UI is a display/state problem, not a functional one.
- `Thinking explicitly disabled (session/global override)` → a session or global
  override is suppressing it. `overrideThinking` is an in-memory map, cleared on
  restart; `alwaysThinkingEnabled` is a settings key defaulting to `true`.

## 3. The real root cause: stale product snapshot

WorkBuddy does not read `~/.workbuddy/models.json` directly at runtime. It
merges it into a snapshot and reads that:

- `C:/Users/Anny1/.workbuddy/product-snapshots/acc-product-config-v3-*.json`
- `C:/Users/Anny1/.workbuddy/local_storage/*.info`

Once a bad merge (for example a `reasoning` block with unsupported fields) lands
in the snapshot, editing `models.json` back does **not** repair it. Restarting
does not either — the snapshot is reused. This is why reverting the config
appeared to do nothing.

Relevant client logic (WorkBuddy 5.12.3, `app.asar`):

```js
// convertInternalModelToOptions
l = canDisableThinking !== false
u = {..., isThinking: false}            // off variant
d = {..., isThinking: true, ...}        // on variant
return supportsReasoning ? (onlyReasoning || !l ? [d] : [u, d]) : [u]
```

`isThinking` is never persisted to disk. It is rebuilt from the model list on
every panel render, which is why the toggle "resets" after a model switch.

## 4. Fix

1. Quit WorkBuddy completely (no residual process).
2. Delete the snapshot and local storage cache:

```bash
rm -f C:/Users/Anny1/.workbuddy/product-snapshots/*.json
rm -f C:/Users/Anny1/.workbuddy/local_storage/*.info
```

3. Start WorkBuddy. It rebuilds the snapshot from `models.json`.

Chat history and project files are untouched; only derived caches are removed.

## 5. What not to do

- Do not add `defaultEffort` / `supportedEfforts` / `summary` to a custom model
  `reasoning` block. The minimal working shape is `{"canDisableThinking": true}`.
- Do not set `canDisableThinking: false` to stop the reset. It does stop the
  reset, but it also removes the ability to turn thinking off — the panel then
  only offers "on". The user rejected this trade-off.
- Do not send test requests to dapang or the Gemini upstream to diagnose this.
  Both are billed per call, and the logs answer the question for free.

## 6. Known unrelated bug

`gemini-3.5-flash-lite` returns `400 invalid argument` for small requests
(<2000 tokens, typically the ~550-token session-title generation) while
requests ≥2000 tokens succeed. `gemini-3.1-flash-lite` is unaffected. This is
independent of the thinking toggle.
