from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Sequence

from .models import CHAT_KIND, FAILURE_KIND
from .ratelimit import RateLimiter

POOL_PREFIX = "pool:"
STICKY_POOL_PREFIX = "sticky-pool:"
_VIRTUAL_PREFIXES = (POOL_PREFIX, STICKY_POOL_PREFIX)
_FAMILY = re.compile(r"gemini-(\d+)")
_LITE = "flash-lite"
_FLASH = "flash"

# Statuses that indict the model rather than the request. A 400/401/403 is the
# Client's or the key's problem, and cooling a sibling for it would only spread
# one bad request across the whole Pool. 429 and 5xx mean "come back later",
# which is exactly what a short Cooldown expresses (ADR 0011).
COOLABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

# Google charges RPD for a Request it accepted and then refused. A 400/401/403
# is the Client's or the key's fault: it must not move Pool routing (ADR 0011).
# Values match COOLABLE_STATUSES today but mean different things — quota
# accounting here, model health there. Transport failures share 502/504 and
# are excluded by _counts_toward_rpd.
RPD_CHARGEABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

# Google resets RPD at midnight Pacific Time. Expressed in Beijing time that
# is 16:00 (UTC+8 vs PST UTC-8), so the local RPD day runs 16:00 -> 15:59:59
# Beijing time. Keep the boundary in Beijing time: no Pacific-timezone
# database lookup, and no need for the owner to think in Pacific time.
BEIJING_TZ = timezone(timedelta(hours=8))
RPD_RESET_HOUR_BEIJING = 16


class PoolConfigError(ValueError):
    """Raised when a [pools] table is invalid."""


@dataclass(frozen=True)
class ModelPool:
    name: str
    members: tuple[str, ...]
    family: str
    tier: str

    @property
    def virtual_name(self) -> str:
        return f"{POOL_PREFIX}{self.name}"


def model_family_tier(model: str) -> tuple[str, str]:
    """Derive the signature-compatibility family and tier from a model name.

    A thought signature is only understood by the family and tier that produced
    it, so a Pool may only contain models that agree on both (ADR 0010).
    """
    match = _FAMILY.search(model)
    family = match.group(1) if match else "unknown"
    lowered = model.lower()
    if _LITE in lowered:
        tier = "lite"
    elif _FLASH in lowered:
        tier = "flash"
    else:
        tier = "other"
    return family, tier


def parse_pools(value: object, rate_limits: Mapping[str, Any]) -> dict[str, ModelPool]:
    """Parse and validate the [pools] config table.

    Pool membership is constrained to one family and tier so drifting inside a
    Pool never crosses a thought-signature compatibility boundary.
    """
    if not isinstance(value, dict):
        return {}
    pools: dict[str, ModelPool] = {}
    for name, raw in value.items():
        pool_name = str(name)
        if not pool_name or any(pool_name.startswith(prefix) for prefix in _VIRTUAL_PREFIXES):
            raise PoolConfigError(f"invalid pool name: {pool_name!r}")
        if not isinstance(raw, dict):
            raise PoolConfigError(f"pool {pool_name!r} must be a table")
        members = raw.get("members")
        if not isinstance(members, list) or not members:
            raise PoolConfigError(f"pool {pool_name!r} needs a non-empty members list")
        names = tuple(str(member) for member in members)
        if len(set(names)) != len(names):
            raise PoolConfigError(f"pool {pool_name!r} has duplicate members")
        for member in names:
            if any(member.startswith(prefix) for prefix in _VIRTUAL_PREFIXES):
                raise PoolConfigError(f"pool {pool_name!r} member cannot be a pool: {member!r}")
            if member not in rate_limits:
                raise PoolConfigError(
                    f"pool {pool_name!r} member {member!r} has no rate_limits entry"
                )
        families = {model_family_tier(member)[0] for member in names}
        tiers = {model_family_tier(member)[1] for member in names}
        if len(families) > 1 or len(tiers) > 1:
            raise PoolConfigError(
                f"pool {pool_name!r} mixes families {sorted(families)} or tiers {sorted(tiers)}"
            )
        pools[pool_name] = ModelPool(
            name=pool_name,
            members=names,
            family=families.pop(),
            tier=tiers.pop(),
        )
    return pools


def _virtual_prefix(model: str | None) -> str | None:
    """Return the recognised virtual-model prefix, if any.

    Both `pool:` and `sticky-pool:` address the same `[pools]` table; they
    differ only in how a member is preferred across Requests (ADR 0013).
    """
    if not isinstance(model, str):
        return None
    for prefix in _VIRTUAL_PREFIXES:
        if model.startswith(prefix):
            return prefix
    return None


def is_pool_name(model: str | None) -> bool:
    """True for either virtual name; `sticky-pool:` is a Pool too (ADR 0013)."""
    return _virtual_prefix(model) is not None


def is_sticky_pool_name(model: str | None) -> bool:
    return isinstance(model, str) and model.startswith(STICKY_POOL_PREFIX)


def pool_for(model: str | None, pools: Mapping[str, ModelPool]) -> ModelPool | None:
    prefix = _virtual_prefix(model)
    if prefix is None:
        return None
    assert model is not None
    return pools.get(model[len(prefix):])


def _day_key(ts: str) -> str:
    """Google's RPD day for a Record, labelled by its Beijing start date.

    Google resets at midnight Pacific Time = 16:00 Beijing time (PST). A day
    therefore runs 16:00 CST to 15:59:59 CST and is named by the date it
    starts. Naive timestamps are read as UTC, as Record timestamps are. Safe
    on malformed timestamps.
    """
    try:
        parsed = datetime.fromisoformat(ts)
    except (ValueError, TypeError):
        return ts[:10]
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    beijing = parsed.astimezone(BEIJING_TZ)
    if beijing.hour < RPD_RESET_HOUR_BEIJING:
        beijing -= timedelta(days=1)
    return beijing.date().isoformat()


# The Bridge manufactures a body when no HTTP response ever arrived. Those
# records carry `source="upstream"` like a genuine refusal but were never
# charged by Google (ADR 0011). New records are tagged in meta; older ones are
# recognised by this marker in the body.
_TRANSPORT_BODY_MARKER = "DSServer upstream "


def _counts_toward_rpd(record: Mapping[str, Any]) -> bool:
    """Whether Google could have charged this Record against RPD.

    Google counts a Request once it arrives, even when the answer is a 429 or
    503 (ADR 0011). On 2026-12-02 the panel showed 5/20 for Gemini 4 Hydrogen
    while the Bridge had only one successful `chat` Record: the other four
    were upstream 503s. Three kinds must not be charged: a local admission
    wall (`source="local"`) and a transport failure where no HTTP response
    landed never reach Google; a 400/401/403 is a Client or key error and
    must not move Pool routing (ADR 0011).
    """
    kind = record.get("kind")
    meta = record.get("meta") or {}
    if kind == CHAT_KIND:
        # An interruption puts a visible marker in the conversation markdown
        # as a chat Record. Its companion failure Record is already charged;
        # charging this one too would count one Google request twice.
        return not meta.get("rpd_exempt")
    if kind != FAILURE_KIND:
        return False
    # A request the owner (or the Client) cut short had already been sent to
    # Google. Its manufactured 499 is not a normal chargeable status, but RPD
    # was consumed when the request arrived, so it must move Pool routing.
    if meta.get("reached_upstream"):
        return True
    response = record.get("response") or {}
    if response.get("source") != "upstream":
        return False
    if response.get("status") not in RPD_CHARGEABLE_STATUSES:
        return False
    if meta.get("transport_error"):
        return False
    return _TRANSPORT_BODY_MARKER not in str(response.get("body") or "")


def rpd_counts(
    records: list[dict[str, Any]],
    members: tuple[str, ...],
    day: str | None = None,
) -> Counter[str]:
    """Count today's Google-charged requests per real model from the Facts Store.

    This is every Request that reached the Upstream — completed chats and
    upstream refusals alike — minus local admission walls and transport
    failures (ADR 0011). A Request cut short by the Owner is still charged —
    it reached Google — and is counted via `meta.reached_upstream`; its
    companion markdown marker is exempt so it is not counted twice (ADR 0012).
    RPD is a Google-side counter the Bridge cannot read directly; Records are
    the authoritative local mirror and survive a restart, so they remain the
    basis for the primary routing signal (ADR 0010).
    """
    target = day or _day_key(datetime.now(timezone.utc).isoformat())
    counts: Counter[str] = Counter({member: 0 for member in members})
    accepted = set(members)
    for record in records:
        if not _counts_toward_rpd(record):
            continue
        if _day_key(str(record.get("ts", ""))) != target:
            continue
        meta = record.get("meta") or {}
        model = meta.get("resolved_model") or (record.get("request") or {}).get("model")
        if model in accepted:
            counts[str(model)] += 1
    return counts


class Cooldown:
    """A short, per-model health window inside the Pool (ADR 0011).

    An upstream 429/503 says nothing about the Bridge's own budget: that model
    is refusing everyone right now. Its RPD count now rises with the refusal
    (ADR 0011), so a member that keeps failing drifts away on its own over the
    day — but that is too slow for a burst. Marking it briefly steers the very
    next request away instead.

    Deliberately in memory only: the Records already hold the failure history,
    and a restart is a legitimate fresh opinion. Admission walls are *not*
    recorded here — they have their own expiry in `RateLimiter`.
    """

    def __init__(
        self,
        seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.seconds = max(0.0, seconds)
        self._clock = clock
        self._until: dict[str, float] = {}

    def mark(self, model: str) -> None:
        """Cool `model` for the configured window; a no-op when disabled."""
        if self.seconds <= 0:
            return
        self._until[model] = self._clock() + self.seconds

    def active(self, model: str) -> bool:
        """True while `model` is still inside its window."""
        until = self._until.get(model)
        if until is None:
            return False
        if self._clock() >= until:
            del self._until[model]
            return False
        return True


@dataclass
class Sticky:
    """Bindings of Conversation keys to last-successful-model."""
    _binds: dict[str, str] = field(default_factory=dict)

    def bind(self, conv_key: str, pool_name: str, model: str) -> None:
        self._binds[f"{conv_key}:{pool_name}"] = model

    def get(self, conv_key: str, pool_name: str) -> str | None:
        return self._binds.get(f"{conv_key}:{pool_name}")

    def unbind(self, conv_key: str, pool_name: str) -> None:
        self._binds.pop(f"{conv_key}:{pool_name}", None)

    def seed(
        self,
        records: Sequence[dict[str, Any]],
        pools: Mapping[str, ModelPool],
        key_of: Callable[[list[dict[str, Any]]], str],
    ) -> None:
        """Warm up sticky bindings from the Facts Store.

        `key_of` is the renderer's `conversation_key`: the same function the
        live routing path uses, so a seeded binding matches a fresh lookup.
        """
        # Scan backward: most recent chat Record that succeeded is the one we want.
        seen: set[tuple[str, str]] = set()
        for record in reversed(records):
            if record.get("kind") != CHAT_KIND:
                continue
            meta = record.get("meta") or {}
            requested = meta.get("requested_model")
            resolved = meta.get("resolved_model")
            if meta.get("interrupted") or meta.get("rpd_exempt"):
                continue
            if not isinstance(requested, str) or not is_sticky_pool_name(requested):
                continue
            if not isinstance(resolved, str):
                continue
            pool = pool_for(requested, pools)
            if pool is None or resolved not in pool.members:
                continue
            key = key_of(record.get("request", {}).get("messages", []))
            if (key, requested) in seen:
                continue
            seen.add((key, requested))
            self.bind(key, requested, resolved)


def choose_member(
    pool: ModelPool,
    limiter: RateLimiter,
    counts: Counter[str],
    *,
    exclude: frozenset[str] = frozenset(),
    cooling: Cooldown | None = None,
    sticky: Sticky | None = None,
    conv_key: str | None = None,
    sticky_name: str | None = None,
) -> str | None:
    """Pick the member with the lowest same-day RPD, then most TPM/RPM headroom.

    `exclude` holds members already tried for this request (local-wall retry,
    issue 03). Returns None when no eligible member remains.

    A Cooling member is ranked last rather than removed: a Pool whose members
    are *all* cooling must still attempt one of them, or the Bridge would turn
    a temporary upstream wobble into its own hard refusal.

    `sticky`/`conv_key` add the last-successful member of this Conversation as
    a priority between Cooling and RPD (ADR 0013): it outranks a less-loaded
    sibling but never a Cooling one.
    """
    eligible = [m for m in pool.members if m not in exclude]
    if not eligible:
        return None

    preferred: str | None = None
    if sticky is not None and conv_key is not None:
        preferred = sticky.get(conv_key, sticky_name or pool.virtual_name)
        if preferred not in pool.members:
            preferred = None

    # Lowest RPD first; among ties prefer most TPM headroom, then RPM, then the
    # pool's configured order (stable via the enumerate index). A cooling
    # member sorts after every fresh one, whatever its RPD says.
    ranked = sorted(
        enumerate(eligible),
        key=lambda pair: (
            cooling is not None and cooling.active(pair[1]),
            preferred != pair[1],
            counts[pair[1]],
            -limiter.headroom(pair[1])[0],
            -limiter.headroom(pair[1])[1],
            pair[0],
        ),
    )
    return ranked[0][1]


def rewrite_model(body: bytes, model: str) -> bytes:
    """Replace the top-level `model` field of a chat request body."""
    import json

    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("chat body must be a JSON object")
    data["model"] = model
    return json.dumps(data, ensure_ascii=False).encode("utf-8")
