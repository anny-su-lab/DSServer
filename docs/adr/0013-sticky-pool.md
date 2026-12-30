# A sticky Pool keeps a Conversation on the member that last worked

The `pool:` virtual name (ADR 0010) re-ranks its members on **every** Request by
that day's RPD, then TPM/RPM headroom. That is the right default for spreading
quota pressure across siblings, but it has a cost the owner noticed on
2026-12-12: successive turns of the **same** Conversation — identical system
prompt and first user message, growing history — can land on three different
real models in a row. Each drift is signature-compatible (Pool members share
family and tier) but the reasoning thread and model behaviour change under the
Client, and the routing decision looks arbitrary from the outside. The owner
wants an opt-in mode where the model that worked last time is reused.

## Decision

Add a second virtual-model prefix, **`sticky-pool:`**, addressing the same
`[pools.<name>]` tables as `pool:`. It is opt-in: the Client selects
`sticky-pool:gemini-3-flash` instead of `pool:gemini-3-flash`; all `pool:`
traffic keeps its current per-Request least-loaded behaviour.

A sticky request routes like this:

1. Derive the Conversation key with `markdown.conversation_key(messages)` —
   the same SHA-1 of the first system and first user messages the renderer uses
   to group Exchanges into a Conversation. The key is stable as history grows;
   key and requested virtual name together form the **sticky key**.
2. Scan the Facts Store backwards for the most recent **effective** Exchange
   with that sticky key: a `chat` Record, no interruption marker, a 2xx
   response, and a `meta.resolved_model` that is still a member of this Pool.
   That model is the `prefer` candidate. Failure Records are deliberately not
   effective — a model that only refused was never "生效".
3. Rank members by `(cooling, is_preferred, RPD, TPM headroom, RPM headroom,
   config order)`. A sticky member therefore wins over a lower RPD sibling,
   but **Cooldown still outranks sticky**: a model that just returned 429/5xx
   is not reused just because it worked earlier. Local TPM/RPM walls keep
   their existing in-Bridge retry against siblings; a successful sibling
   writes a new chat Record and becomes the next sticky model.
4. Nothing is written to a new state file. Stickiness is *derived* from the
   Records, which are already the single source of truth and survive a
   restart. A restart is a legitimate fresh opinion about health (ADR 0011),
   but not amnesia about which model last answered this Conversation.

The bridge logs `[sticky] HH:MM:SS <model> | conv=<key8> | new|reused|drift`,
and each sticky chat Record carries `meta.sticky` plus the usual
`requested_model` / `resolved_model`, so the decision is visible in both the
console and the Facts Store.

## Considered Options

- **Make `pool:` itself sticky**: breaks the load-balancing behaviour existing
  Clients rely on and cannot be opted into per Conversation. Rejected: the new
  prefix leaves both policies available without a config flag.
- **Keep an in-memory `conversation key -> model` dict**: cheap, but loses the
  binding on every restart and introduces a second, non-Record source of
  truth. Rejected: `rpd_counts` already scans Records on every Request, so a
  backwards scan is not a new cost class, and "上次生效" is literally a Record.
- **Sticky as a hard bind with no drift**: a cooled or walled member would be
  retried forever and the Client would see repeated 429s. Rejected: Cooldown
  (ADR 0011) and local-wall retry (ADR 0010) must stay in force; sticky is a
  priority, not a lock.
- **Key by the full message history**: changes on every turn, so it would
  never stick. Rejected: the renderer's Conversation key is already the
  project's definition of "same Conversation" (GLOSSARY).

## Consequences

- Pool membership is unchanged: one family and one tier, so drifting between
  sticky and sibling never crosses a thought-signature boundary.
- A sticky Conversation is free to drift when its member is cooling or behind
  a local wall; after that successful sibling turn the binding follows the
  sibling. Sticky is "prefer last effective", not "never move".
- Different Conversations using the same `sticky-pool:` name bind
  independently, so quota pressure still spreads across the Pool at
  Conversation granularity — only within a Conversation is it deliberately
  concentrated.
- Two requests that produce the same Conversation key but different virtual
  names (e.g. `pool:` and `sticky-pool:`) do not share a binding: the
  requested virtual name is part of the sticky key.
- `is_pool_name()` now recognises both prefixes; the unknown-pool 400 and the
  cooldown guard apply to `sticky-pool:` names unchanged.
