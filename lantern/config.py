"""Settings for Lantern, read from the environment / .env.

Every setting has a working default except the model provider's key, so a .env
with OPENAI_API_KEY (or ANTHROPIC_API_KEY) is enough to boot. Lantern can share
a Mongo database with other services: it only touches collections that start
with COLLECTION_PREFIX.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The provider SDKs read os.environ directly (OPENAI_API_KEY, ANTHROPIC_API_KEY)
# and never see pydantic's view, so load the file into the environment.
load_dotenv()

PACKAGE = Path(__file__).parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ── The agent ────────────────────────────────────────────────────────────
    # A folder holding AGENTS.md (who it is, how it acts), files/ (what it
    # answers from, read only) and optionally skills/<topic>/SKILL.md.
    agent_dir: Path = Path("agent")
    # Names the agent in run records, so runs from different deploys of
    # Lantern sharing one database can be told apart.
    agent_id: str = "lantern"

    # ── Model (see llm.py) ───────────────────────────────────────────────────
    model: str = "openai:gpt-6-luna"
    temperature: float | None = None
    reasoning_effort: str | None = None
    # OpenAI refuses function tools with reasoning on /v1/chat/completions for
    # these, and a Deep Agent always binds tools, so they are sent
    # reasoning_effort='none' unless REASONING_EFFORT says otherwise.
    reasoning_effort_none_models: str = "gpt-5.6-luna,gpt-6-luna"
    request_timeout_seconds: float = 60.0
    max_output_tokens: int = 4_096
    llm_base_url: str = ""
    llm_api_key: str = ""
    # Graph steps per turn. A Deep Agent spends two per tool call (model, tool),
    # and finding an answer in files is several calls (ls, grep, read_file...).
    recursion_limit: int = 100

    # ── Callers ──────────────────────────────────────────────────────────────
    # The bearer token every request except /healthz must carry. Empty switches
    # the check off, which is only fine on localhost. With it set, the caller
    # (your backend) is trusted to say whose request it is in X-User-Id.
    api_key: str = ""

    # ── Persistence ──────────────────────────────────────────────────────────
    mongo_url: str = "mongodb://localhost:27017"
    mongo_db: str = "lantern"
    collection_prefix: str = "lantern_"
    mongo_connect_timeout_ms: int = 10_000
    mongo_server_selection_timeout_ms: int = 10_000
    checkpoint_ttl_seconds: int | None = None
    record_prompts: bool = True
    run_ttl_seconds: int | None = None
    idempotency_ttl_seconds: int = 24 * 60 * 60

    # ── Per-user limits (limits.py) ──────────────────────────────────────────
    user_limit_window_seconds: int = 60
    user_turn_limit: int = 60
    user_cost_limit_usd: float = 1.0
    # Over a day: what one person may use, and what everyone together may spend
    # on the provider key. These are the bounds that protect the bill.
    user_daily_turn_limit: int = 500
    user_daily_cost_limit_usd: float = 5.0
    global_daily_cost_limit_usd: float = 50.0

    # ── Sessions and turns ───────────────────────────────────────────────────
    session_title_chars: int = 60
    max_message_chars: int = 32_000
    redis_url: str = ""
    turn_lock_ttl_seconds: int = 120

    # ── Server ───────────────────────────────────────────────────────────────
    host: str = "127.0.0.1"
    port: int = 8020
    log_level: str = "INFO"

    @field_validator("checkpoint_ttl_seconds", "run_ttl_seconds", "temperature", "reasoning_effort", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """`CHECKPOINT_TTL_SECONDS=` in a .env means "unset", not ""."""
        return None if value in ("", None) else value

    @field_validator("reasoning_effort")
    @classmethod
    def _effort_is_one_openai_accepts(cls, value: str | None) -> str | None:
        """A typo is a 400 on every turn, so refuse it at boot."""
        allowed = ("none", "minimal", "low", "medium", "high")
        if value is not None and value not in allowed:
            raise ValueError(f"REASONING_EFFORT must be one of {', '.join(allowed)} (got {value!r})")
        return value

    def collection(self, name: str) -> str:
        return f"{self.collection_prefix}{name}"

    @property
    def files_dir(self) -> Path:
        return self.agent_dir / "files"

    @property
    def skills_dir(self) -> Path:
        return self.agent_dir / "skills"


settings = Settings()
