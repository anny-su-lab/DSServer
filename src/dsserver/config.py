from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .pool import ModelPool, PoolConfigError, parse_pools
from .ratelimit import RateLimit

DEFAULT_DEEP_PATHS: tuple[str, ...] = ("/chat/completions", "/v1/chat/completions")
TOKENIZER_LABEL = "deepseek_v4"

DEFAULT_HEADER_WHITELIST: tuple[str, ...] = (
    "user-agent",
    "x-title",
    "x-stainless-lang",
    "x-stainless-package-version",
    "x-stainless-os",
    "x-stainless-arch",
    "x-stainless-runtime",
    "x-stainless-runtime-version",
    "x-stainless-retry-count",
    "content-type",
    "accept",
)


@dataclass
class Config:
    upstream_base_url: str = "https://api.deepseek.com"
    bind: str = "0.0.0.0"
    port: int = 8787
    test_port: int = 8789
    smart_zone_tokens: int = 150000
    deep_paths: list[str] = field(default_factory=lambda: list(DEFAULT_DEEP_PATHS))
    store_dir: Path = field(default_factory=lambda: Path("data"))
    keep_raw_sse: bool = True
    header_whitelist: list[str] = field(default_factory=lambda: list(DEFAULT_HEADER_WHITELIST))
    rate_limits: dict[str, RateLimit] = field(default_factory=dict)
    pools: dict[str, ModelPool] = field(default_factory=dict)
    gemini_thinking: bool = False
    # Google rejects function-call arguments whose JSON repeats an object key;
    # repair those strings before forwarding (see toolargs.py). Off for the
    # DeepSeek instance, which stays transparent.
    dedupe_tool_arguments: bool = False
    # Seconds a Pool member is skipped after an Upstream 429/5xx (ADR 0011).
    # Zero disables cooling and restores the old always-pick-the-freest rule.
    cooldown_seconds: float = 60.0

    def port_for(self, env: str) -> int:
        return self.test_port if env == "test" else self.port

    @property
    def log_path(self) -> Path:
        return self.store_dir / "exchanges.jsonl"

    @property
    def conversations_dir(self) -> Path:
        return self.store_dir / "conversations"

    @property
    def index_path(self) -> Path:
        return self.store_dir / "index.md"

    @property
    def tokenizer_dir(self) -> Path:
        return self.store_dir / "tokenizers" / TOKENIZER_LABEL

    @property
    def epub_dir(self) -> Path:
        return self.store_dir / "epub"

    @property
    def epub_inbox_dir(self) -> Path:
        return self.epub_dir / "inbox"

    @property
    def epub_out_dir(self) -> Path:
        return self.epub_dir / "out"

    @property
    def epub_work_dir(self) -> Path:
        return self.epub_dir / "work"


def load_config(path: str | Path = "config.toml") -> Config:
    config_path = Path(path)
    if not config_path.exists():
        return Config()
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    rate_limits = _load_rate_limits(data.get("rate_limits"))
    try:
        pools = parse_pools(data.get("pools"), rate_limits)
    except PoolConfigError as exc:
        raise PoolConfigError(f"{config_path}: {exc}") from exc
    return Config(
        upstream_base_url=str(data.get("upstream_base_url", Config.upstream_base_url)),
        bind=str(data.get("bind", Config.bind)),
        port=int(data.get("port", Config.port)),
        test_port=int(data.get("test_port", Config.test_port)),
        smart_zone_tokens=int(data.get("smart_zone_tokens", Config.smart_zone_tokens)),
        deep_paths=list(data.get("deep_paths", DEFAULT_DEEP_PATHS)),
        store_dir=Path(data.get("store_dir", "data")),
        keep_raw_sse=bool(data.get("keep_raw_sse", True)),
        header_whitelist=list(data.get("header_whitelist", DEFAULT_HEADER_WHITELIST)),
        rate_limits=rate_limits,
        pools=pools,
        gemini_thinking=bool(data.get("gemini_thinking", False)),
        dedupe_tool_arguments=bool(data.get("dedupe_tool_arguments", False)),
        cooldown_seconds=float(data.get("cooldown_seconds", Config.cooldown_seconds)),
    )


def _load_rate_limits(value: object) -> dict[str, RateLimit]:
    if not isinstance(value, dict):
        return {}
    limits: dict[str, RateLimit] = {}
    for model, raw in value.items():
        if not isinstance(raw, dict):
            continue
        rpm, tpm = raw.get("rpm"), raw.get("tpm")
        if isinstance(rpm, int) and isinstance(tpm, int) and rpm > 0 and tpm > 0:
            limits[str(model)] = RateLimit(rpm=rpm, tpm=tpm)
    return limits
