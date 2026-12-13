"""Provider-agnostic chat models, cached per model name.

`init_chat_model` is langchain's built-in router: give it "provider:model" and it
returns the right client. Switching provider is config, not code.

    MODEL=openai:gpt-6-luna
    MODEL=anthropic:claude-opus-5

Anything with an OpenAI-compatible endpoint — Kimi/Moonshot, Groq, Together,
OpenRouter, a local vLLM — works through the `openai` provider plus
`LLM_BASE_URL` and `LLM_API_KEY`:

    MODEL=openai:kimi-k2
    LLM_BASE_URL=https://api.moonshot.ai/v1
    LLM_API_KEY=sk-...

Native providers read their own key from the environment (OPENAI_API_KEY,
ANTHROPIC_API_KEY). Lantern installs the openai and anthropic packages; another
provider needs its langchain package added to pyproject.toml.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from .config import settings

log = logging.getLogger("lantern.llm")

# Providers whose client accepts `base_url` / `api_key`. Passing base_url to one
# that doesn't (google_genai takes client_options instead) is a construction
# error, so the override is scoped rather than applied blindly.
_OPENAI_COMPATIBLE = frozenset(
    {
        "openai",
        "azure_openai",
        "deepseek",
        "together",
        "groq",
        "openrouter",
        "xai",
        "fireworks",
        "perplexity",
        "upstage",
        "baseten",
        "ollama",
        "litellm",
    }
)


def provider_of(model_name: str) -> str | None:
    """The `provider` half of "provider:model", if it was given one."""
    provider, separator, _ = model_name.partition(":")
    return provider if separator else None


def _overrides(model_name: str) -> dict:
    """Endpoint overrides for an OpenAI-compatible provider, if configured."""
    if not settings.llm_base_url and not settings.llm_api_key:
        return {}

    provider = provider_of(model_name)
    if provider is None:
        log.warning(
            "LLM_BASE_URL/LLM_API_KEY are set but MODEL=%r has no provider "
            "prefix, so the override can't be applied safely — write it as "
            "'openai:%s'",
            model_name,
            model_name,
        )
        return {}
    if provider not in _OPENAI_COMPATIBLE:
        log.warning(
            "LLM_BASE_URL/LLM_API_KEY are set but provider %r does not accept "
            "them — ignoring. Use the 'openai' provider for an "
            "OpenAI-compatible endpoint.",
            provider,
        )
        return {}

    overrides = {}
    if settings.llm_base_url:
        overrides["base_url"] = settings.llm_base_url
    if settings.llm_api_key:
        overrides["api_key"] = settings.llm_api_key
    return overrides


def _reasoning_effort(model_name: str) -> str | None:
    """The `reasoning_effort` to send, or None to leave it out of the request.

    Two separate jobs. An explicit REASONING_EFFORT is honoured for any
    OpenAI-shaped provider and ignored (with a warning) elsewhere — nobody
    else's client takes the parameter.

    Failing that, the models in REASONING_EFFORT_NONE_MODELS are forced to
    'none', because they are otherwise unusable here: they reason by default and
    OpenAI refuses function tools alongside reasoning on
    /v1/chat/completions — a hard 400 on every turn, since every agent binds
    tools. The alternative to forcing it is the parameter OpenAI's own error
    message tells you to set, which is a poor thing to make you discover from a
    stack trace.

    The forced default is scoped to OpenAI itself: `gpt-5.6-luna` behind an
    LLM_BASE_URL is some other endpoint serving that name, and its answer to an
    unexpected body field is its own business.
    """
    provider = provider_of(model_name)

    if settings.reasoning_effort is not None:
        if provider in _OPENAI_COMPATIBLE:
            return settings.reasoning_effort
        log.warning(
            "REASONING_EFFORT is set but provider %r does not accept it — "
            "ignoring.",
            provider,
        )
        return None

    if provider != "openai" or settings.llm_base_url:
        return None

    _, _, bare = model_name.rpartition(":")
    prefixes = [
        prefix.strip() for prefix in settings.reasoning_effort_none_models.split(",")
    ]
    if any(prefix and bare.startswith(prefix) for prefix in prefixes):
        log.info(
            "%s is sent reasoning_effort='none': OpenAI rejects function tools "
            "with reasoning on /v1/chat/completions, and every agent here binds "
            "tools. Set REASONING_EFFORT to override.",
            bare,
        )
        return "none"
    return None


@lru_cache(maxsize=None)
def chat_model(model_name: str | None = None) -> BaseChatModel:
    """The conversational model for one agent."""
    name = model_name or settings.model
    kwargs = _overrides(name)

    # Only sent when explicitly configured. `temperature` is *removed* on the
    # current Anthropic models (Opus 5, Fable 5, Opus 4.8/4.7) and returns a
    # 400 — so a non-None default would break the shipped default MODEL.
    if settings.temperature is not None:
        kwargs["temperature"] = settings.temperature

    effort = _reasoning_effort(name)
    if effort is not None:
        kwargs["reasoning_effort"] = effort

    # Unlike `reasoning_effort`, this needs no per-provider branching: langchain
    # maps `timeout` onto whatever each client calls it (ChatAnthropic's
    # `default_request_timeout`, ChatOpenAI's `request_timeout`). Verified
    # reaching the underlying SDK client on openai, anthropic, google_genai and
    # deepseek.
    if settings.request_timeout_seconds > 0:
        kwargs["timeout"] = settings.request_timeout_seconds

    # The agent's own ceiling on one answer.
    if settings.max_output_tokens > 0:
        kwargs["max_tokens"] = settings.max_output_tokens

    return init_chat_model(name, **kwargs)
