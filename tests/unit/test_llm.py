"""Provider switching is env-only.

No network and no real keys: constructing a client is enough to prove the wiring,
since that is where the provider is resolved and the overrides applied. Dummy
keys satisfy the constructors' validation.

Only openai and anthropic are covered: they are the providers lantern declares
as dependencies.
"""

from __future__ import annotations

import logging

import pydantic
import pytest

from lantern import llm
from lantern.config import Settings, settings

PROVIDERS = [
    ("openai:gpt-4o-mini", "OPENAI_API_KEY", "ChatOpenAI"),
    ("anthropic:claude-opus-5", "ANTHROPIC_API_KEY", "ChatAnthropic"),
]


@pytest.fixture(autouse=True)
def _clean_model_settings(monkeypatch):
    """chat_model is lru_cached on the model name, and a developer's .env may
    set any of these knobs; start every test from the shipped defaults."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(settings, "llm_base_url", "")
    monkeypatch.setattr(settings, "llm_api_key", "")
    monkeypatch.setattr(settings, "reasoning_effort", None)
    monkeypatch.setattr(settings, "temperature", None)
    llm.chat_model.cache_clear()
    yield
    llm.chat_model.cache_clear()


@pytest.mark.parametrize("model,_key_var,expected", PROVIDERS)
def test_each_provider_resolves_to_its_client(model, _key_var, expected):
    """Changing MODEL is the whole integration: no code path per provider."""
    assert type(llm.chat_model(model)).__name__ == expected


def test_temperature_is_not_sent_unless_configured():
    """It is removed on current Anthropic models and returns a 400, so a
    non-None default would break them."""
    client = llm.chat_model("anthropic:claude-opus-5")
    assert getattr(client, "temperature", None) is None


def test_temperature_is_sent_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "temperature", 0.3)
    assert llm.chat_model("openai:gpt-4o-mini").temperature == 0.3


# ── reasoning models ────────────────────────────────────────────────────────
#
# OpenAI refuses function tools alongside reasoning on /v1/chat/completions, and
# a Deep Agent always binds tools, so a model that reasons by default is a 400
# on its first turn unless it is sent reasoning_effort='none'.


def test_gpt_6_luna_is_sent_reasoning_effort_none():
    """The shipped default MODEL; without this it 400s on every turn."""
    assert llm.chat_model("openai:gpt-6-luna").reasoning_effort == "none"


def test_gpt_5_6_luna_is_sent_reasoning_effort_none():
    assert llm.chat_model("openai:gpt-5.6-luna").reasoning_effort == "none"


def test_the_forced_none_is_a_prefix_match():
    """Dated or suffixed snapshots of a listed model need it just as much."""
    assert llm.chat_model("openai:gpt-6-luna-2026-11-01").reasoning_effort == "none"


def test_unlisted_openai_models_are_left_alone():
    """Sending the parameter to a model that doesn't want it is its own 400."""
    for model in ("openai:gpt-4o-mini", "openai:gpt-5.6-sol"):
        assert llm.chat_model(model).reasoning_effort is None


def test_an_explicit_effort_overrides_the_forced_none(monkeypatch):
    monkeypatch.setattr(settings, "reasoning_effort", "high")
    assert llm.chat_model("openai:gpt-6-luna").reasoning_effort == "high"


def test_effort_is_not_sent_to_a_provider_that_rejects_it(monkeypatch, caplog):
    """Passing it to ChatAnthropic is a construction error, not a wasted field."""
    monkeypatch.setattr(settings, "reasoning_effort", "low")
    with caplog.at_level(logging.WARNING, logger="lantern.llm"):
        client = llm.chat_model("anthropic:claude-opus-5")

    assert type(client).__name__ == "ChatAnthropic"
    assert any("does not accept it" in r.getMessage() for r in caplog.records)


def test_the_forced_none_does_not_reach_a_third_party_endpoint(monkeypatch):
    """A model of that name behind LLM_BASE_URL is somebody else's server."""
    monkeypatch.setattr(settings, "llm_base_url", "https://api.example.invalid/v1")
    monkeypatch.setattr(settings, "llm_api_key", "sk-not-real")
    assert llm.chat_model("openai:gpt-6-luna").reasoning_effort is None


def test_a_typoed_effort_is_refused_at_boot():
    """A bad value is a 400 on every turn, so it fails at construction instead."""
    with pytest.raises(pydantic.ValidationError):
        Settings(reasoning_effort="lowish")
    assert Settings(reasoning_effort="").reasoning_effort is None


# ── OpenAI-compatible endpoints ─────────────────────────────────────────────


def test_base_url_override_reaches_the_client(monkeypatch):
    """How Kimi/Moonshot and friends work, with no dedicated package."""
    monkeypatch.setattr(settings, "llm_base_url", "https://api.moonshot.ai/v1")
    monkeypatch.setattr(settings, "llm_api_key", "sk-kimi-not-real")

    client = llm.chat_model("openai:kimi-k2")
    assert str(client.openai_api_base) == "https://api.moonshot.ai/v1"
    assert client.model_name == "kimi-k2"


def test_base_url_is_ignored_for_a_provider_that_rejects_it(monkeypatch, caplog):
    monkeypatch.setattr(settings, "llm_base_url", "https://example.invalid/v1")
    with caplog.at_level(logging.WARNING, logger="lantern.llm"):
        client = llm.chat_model("anthropic:claude-opus-5")

    assert type(client).__name__ == "ChatAnthropic"
    assert any("does not accept" in r.getMessage() for r in caplog.records)


def test_base_url_without_a_provider_prefix_warns_rather_than_guessing(
    monkeypatch, caplog
):
    monkeypatch.setattr(settings, "llm_base_url", "https://api.moonshot.ai/v1")
    with caplog.at_level(logging.WARNING, logger="lantern.llm"):
        llm.chat_model("gpt-4o-mini")  # no "openai:" prefix
    assert any("no provider prefix" in r.getMessage() for r in caplog.records)


def test_no_override_when_neither_setting_is_present():
    client = llm.chat_model("openai:gpt-4o-mini")
    assert "moonshot" not in str(client.openai_api_base or "")


def test_provider_of_parses_the_prefix():
    assert llm.provider_of("google_genai:gemini-2.5-flash") == "google_genai"
    assert llm.provider_of("openai:kimi-k2") == "openai"
    assert llm.provider_of("gpt-4o-mini") is None


# ── request timeout and output cap ──────────────────────────────────────────
#
# langchain passes `timeout=None` explicitly when none is given, which overrides
# the OpenAI SDK's own default with nothing. A hung connection then holds the
# turn, and the session lock with it, forever.

# Each client stores it under its own name; llm.py passes the one portable
# spelling (`timeout`) and trusts langchain to translate.
_TIMEOUT_FIELD = {
    "openai:gpt-4o-mini": "request_timeout",
    "anthropic:claude-opus-5": "default_request_timeout",
}


@pytest.mark.parametrize("model,_key_var,_expected", PROVIDERS)
def test_the_timeout_reaches_every_provider(monkeypatch, model, _key_var, _expected):
    monkeypatch.setattr(settings, "request_timeout_seconds", 10.0)
    assert getattr(llm.chat_model(model), _TIMEOUT_FIELD[model]) == 10.0


def test_zero_disables_the_timeout(monkeypatch):
    """The escape hatch, for a model that legitimately takes minutes."""
    monkeypatch.setattr(settings, "request_timeout_seconds", 0)
    assert llm.chat_model("openai:gpt-4o-mini").request_timeout is None


def test_the_output_cap_is_sent(monkeypatch):
    monkeypatch.setattr(settings, "max_output_tokens", 123)
    assert llm.chat_model("openai:gpt-4o-mini").max_tokens == 123


def test_the_shipped_default_bounds_a_hang():
    assert Settings.model_fields["request_timeout_seconds"].default == 60.0
