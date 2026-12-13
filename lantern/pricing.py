"""Token cost, from a rate table you own.

Rates live in pricing.yaml rather than in code, because provider pricing changes
and a stale hard-coded number silently produces wrong money. A model missing from
the table yields `cost: null` — a visible gap is better than a confident guess.

Cached input is priced separately. Every provider we support discounts a cache
hit heavily (Anthropic to a tenth of the input rate, Google to a quarter) and
some charge a premium for the write, so pricing the whole prompt at the flat
`input` rate is wrong in both directions at once. `estimate` therefore takes the
cache counts apart from the total and prices each at its own rate — and reports
`saved_usd`, what the cache was worth against paying full price for the same
tokens. That figure is what tells you whether caching is actually earning its
keep; it goes NEGATIVE on a turn that writes more than it reads, which is the
honest answer for a first turn or a cache that keeps getting invalidated.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import yaml

log = logging.getLogger("lantern.pricing")

# Dated snapshots price the same as their alias: `claude-haiku-4-5-20251001`,
# `gpt-4o-2024-11-20`. Without stripping these, a pinned model — which is what
# you want in production — silently reports no cost at all.
_DATE_SUFFIX = re.compile(r"-(?:20\d{2}-\d{2}-\d{2}|20\d{6})$")

# Round to the nearest ten-millionth of a dollar: a single cheap turn can cost
# well under a cent, and rounding to cents would report every one of them as $0.
_PLACES = 7

# What to charge cache tokens when the table has no rate for them, in order of
# preference. Falling back to `input` is deliberately the *expensive* end: an
# over-estimate shows up in the run's `rate_per_mtok` as a cache rate equal to
# the input rate, whereas a guessed discount would just quietly under-bill.
_CACHE_RATES = {
    "cache_read": ("cache_read", "input"),
    "cache_write": ("cache_write", "input"),
    # A missing 1h rate falls to the 5m one before `input`: both are premiums
    # over input, so it is the closer of the two wrong answers.
    "cache_write_1h": ("cache_write_1h", "cache_write", "input"),
}


@lru_cache(maxsize=1)
def _rates() -> dict[str, dict[str, float]]:
    """Flatten `provider: {model: rates}` into lookups by bare and prefixed name."""
    path = Path(__file__).parent / "pricing.yaml"
    if not path.exists():
        return {}

    raw = yaml.safe_load(path.read_text()) or {}
    flat: dict[str, dict[str, float]] = {}
    for provider, models in raw.items():
        for model, rates in (models or {}).items():
            flat[model] = rates
            flat[f"{provider}:{model}"] = rates
    return flat


def reload_rates() -> None:
    """Pick up an edit to pricing.yaml without restarting."""
    _rates.cache_clear()


def rate_for(model: str | None) -> dict[str, float] | None:
    """Rates for a model.

    Accepts "provider:model" or a bare name, and falls back to the undated alias
    for a pinned snapshot.
    """
    if not model:
        return None
    table = _rates()
    if model in table:
        return table[model]

    # Providers report the bare model name in usage metadata even when the
    # request named it provider-prefixed.
    _, _, bare = model.rpartition(":")
    if bare in table:
        return table[bare]

    undated = _DATE_SUFFIX.sub("", bare)
    if undated != bare and undated in table:
        return table[undated]

    log.debug("no pricing entry for %r — cost will be reported as null", model)
    return None


def estimate(
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_1h_tokens: int = 0,
) -> dict | None:
    """Cost of one call in USD, or None if the model isn't in the table.

    `input_tokens` is the TOTAL prompt, cached tokens included — which is what
    langchain reports for every provider, though they disagree underneath:
    Anthropic's own `input_tokens` excludes cache tokens and the integration
    adds them back, while OpenAI's and Google's include them already. The cache
    counts are a breakdown of that total, so they come out of it here rather
    than being added on top.

    `input_usd` is therefore the cost of the UNCACHED remainder, not of the
    whole prompt. `total_usd` is still the whole call.
    """
    rates = rate_for(model)
    if rates is None:
        return None

    cached = {
        "cache_read": cache_read_tokens or 0,
        "cache_write": cache_write_tokens or 0,
        "cache_write_1h": cache_write_1h_tokens or 0,
    }
    # Clamped: a provider that ever reports a breakdown larger than its own
    # total would otherwise produce a negative charge.
    uncached = max(0, (input_tokens or 0) - sum(cached.values()))

    applied: dict[str, float] = {}
    charged = {"cache_read": 0.0, "cache_write": 0.0}
    for key, tokens in cached.items():
        if not tokens:
            continue
        rate_key = next(k for k in _CACHE_RATES[key] if k in rates)
        if rate_key != key:
            log.debug(
                "%s has no %r rate — those tokens are priced as %r",
                model, key, rate_key,
            )
        applied[key] = rates[rate_key]
        # 5m and 1h writes are separate rates but one line on the bill.
        bucket = "cache_read" if key == "cache_read" else "cache_write"
        charged[bucket] += tokens / 1_000_000 * rates[rate_key]

    input_usd = round(uncached / 1_000_000 * rates["input"], _PLACES)
    output_usd = round((output_tokens or 0) / 1_000_000 * rates["output"], _PLACES)
    cache_read_usd = round(charged["cache_read"], _PLACES)
    cache_write_usd = round(charged["cache_write"], _PLACES)

    # What the same prompt would have cost with no cache involved at all.
    uncached_usd = round(
        (input_tokens or 0) / 1_000_000 * rates["input"], _PLACES
    )
    return {
        "currency": "USD",
        "input_usd": input_usd,
        "output_usd": output_usd,
        "cache_read_usd": cache_read_usd,
        "cache_write_usd": cache_write_usd,
        "saved_usd": round(
            uncached_usd - input_usd - cache_read_usd - cache_write_usd, _PLACES
        ),
        "total_usd": round(
            input_usd + output_usd + cache_read_usd + cache_write_usd, _PLACES
        ),
        # Only the rates actually used, so a run records what it was priced
        # with — including the fallback above, which is visible here as a cache
        # rate that equals the input rate.
        "rate_per_mtok": {
            "input": rates["input"],
            "output": rates["output"],
            **applied,
        },
    }


def total(costs: list[dict | None]) -> dict:
    """Sum per-step costs. `priced` vs `unpriced` says how much of the turn the
    figure actually covers — a total over half-priced steps is misleading."""
    priced = [c for c in costs if c]
    summed = {
        # `.get` rather than `[]`: a run stored before cache pricing existed
        # has no cache keys, and re-totalling one should not raise.
        key: round(sum(c.get(key) or 0 for c in priced), _PLACES)
        for key in (
            "total_usd",
            "input_usd",
            "output_usd",
            "cache_read_usd",
            "cache_write_usd",
            "saved_usd",
        )
    }
    return {
        "currency": "USD",
        **summed,
        "priced": len(priced),
        "unpriced": len(costs) - len(priced),
    }


def known_models() -> list[str]:
    """Bare model names present in the table (deduplicated of prefixed aliases)."""
    return sorted({m for m in _rates() if ":" not in m})
