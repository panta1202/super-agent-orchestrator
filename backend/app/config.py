"""Runtime configuration, loaded from environment variables (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    protocol: str = field(default_factory=lambda: os.getenv("LLM_PROTOCOL", "mock"))
    base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.anthropic.com"))
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    main_model: str = field(default_factory=lambda: os.getenv("LLM_MAIN_MODEL", "claude-sonnet-4-5"))
    sub_model: str = field(default_factory=lambda: os.getenv("LLM_SUB_MODEL", "claude-haiku-4-5"))
    # USD per 1M tokens.
    price_main_in: float = field(default_factory=lambda: _f("PRICE_MAIN_IN", 3.0))
    price_main_out: float = field(default_factory=lambda: _f("PRICE_MAIN_OUT", 15.0))
    price_sub_in: float = field(default_factory=lambda: _f("PRICE_SUB_IN", 1.0))
    price_sub_out: float = field(default_factory=lambda: _f("PRICE_SUB_OUT", 5.0))
    max_concurrency: int = field(default_factory=lambda: _i("LLM_MAX_CONCURRENCY", 4))
    total_token_budget: int = field(default_factory=lambda: _i("DEFAULT_TOTAL_TOKEN_BUDGET", 60000))
    total_seconds: float = field(default_factory=lambda: _f("DEFAULT_TOTAL_SECONDS", 240))
    max_depth: int = field(default_factory=lambda: _i("DEFAULT_MAX_DEPTH", 2))
    max_parallel_agents: int = field(default_factory=lambda: _i("DEFAULT_MAX_PARALLEL_AGENTS", 4))
    max_steps_per_agent: int = field(default_factory=lambda: _i("DEFAULT_MAX_STEPS_PER_AGENT", 6))
    max_total_agents: int = field(default_factory=lambda: _i("DEFAULT_MAX_TOTAL_AGENTS", 12))


def get_settings() -> Settings:
    return Settings()
