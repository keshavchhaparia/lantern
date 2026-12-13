"""Cost estimation. Synchronous — no asyncio mark on this module."""

from __future__ import annotations

import pytest

from lantern import pricing


def test_known_model_costs_what_the_table_says():
    cost = pricing.estimate("gpt-4o-mini", 1_000_000, 1_000_000)
    assert cost["input_usd"] == 0.15
    assert cost["output_usd"] == 0.60
    assert cost["total_usd"] == 0.75


def test_provider_prefixed_and_bare_names_both_resolve():
    """Requests name `openai:gpt-4o-mini`; usage metadata reports `gpt-4o-mini`."""
    prefixed = pricing.estimate("openai:gpt-4o-mini", 1000, 500)
    bare = pricing.estimate("gpt-4o-mini", 1000, 500)
    assert prefixed == bare


def test_unknown_model_yields_no_cost_rather_than_a_guess():
    assert pricing.estimate("some-model-we-never-priced", 1000, 1000) is None
    assert pricing.estimate(None, 1000, 1000) is None


def test_zero_and_missing_token_counts_are_free_not_an_error():
    assert pricing.estimate("gpt-4o-mini", 0, 0)["total_usd"] == 0.0


def test_small_costs_do_not_round_away_to_zero():
    """A cheap turn is fractions of a cent — 2dp rounding would report $0."""
    cost = pricing.estimate("gpt-4o-mini", 400, 30)
    assert cost["total_usd"] > 0


def test_rates_are_reported_alongside_the_figure():
    """So a stored run can be re-checked against the table it was priced with."""
    cost = pricing.estimate("claude-opus-5", 1000, 1000)
    assert cost["rate_per_mtok"] == {"input": 5.00, "output": 25.00}


def test_total_sums_and_reports_coverage():
    costs = [
        pricing.estimate("gpt-4o-mini", 1_000_000, 0),
        pricing.estimate("gpt-4o-mini", 1_000_000, 0),
        None,  # a step whose model wasn't in the table
    ]
    result = pricing.total(costs)
    assert result["total_usd"] == 0.30
    assert (result["priced"], result["unpriced"]) == (2, 1)


def test_total_of_nothing_is_zero():
    assert pricing.total([])["total_usd"] == 0.0
    assert pricing.total([None, None])["unpriced"] == 2


def test_the_shipped_table_covers_the_configured_model():
    """A default install should be able to price its own traffic."""
    from lantern.config import settings

    assert pricing.rate_for(settings.model) is not None, (
        f"{settings.model} is missing from pricing.yaml — costs will report null"
    )


def test_every_table_entry_is_well_formed():
    optional = {"cache_read", "cache_write", "cache_write_1h"}
    for model in pricing.known_models():
        rates = pricing.rate_for(model)
        assert {"input", "output"} <= set(rates) <= {"input", "output"} | optional, model
        assert all(rate > 0 for rate in rates.values()), model
        # Output is dearer than input on every provider's published pricing;
        # an inversion is almost always a transposed pair of numbers.
        assert rates["output"] >= rates["input"], f"{model} looks transposed"


def test_cache_rates_sit_on_the_right_side_of_the_input_rate():
    """A hit is always cheaper than fresh input and a write always dearer.

    Both directions catch the same slip: a cache rate typed into the wrong key.
    """
    for model in pricing.known_models():
        rates = pricing.rate_for(model)
        if "cache_read" in rates:
            assert rates["cache_read"] < rates["input"], f"{model} cache_read"
        for key in ("cache_write", "cache_write_1h"):
            if key in rates:
                assert rates[key] > rates["input"], f"{model} {key}"
        if {"cache_write", "cache_write_1h"} <= set(rates):
            assert rates["cache_write_1h"] > rates["cache_write"], model


# ── cached input ─────────────────────────────────────────────────────────────


def test_a_cache_hit_costs_a_fraction_of_the_same_tokens_uncached():
    hit = pricing.estimate("claude-opus-5", 1_000_000, 0, cache_read_tokens=1_000_000)
    miss = pricing.estimate("claude-opus-5", 1_000_000, 0)
    assert hit["total_usd"] == 0.5  # 0.1x of $5.00
    assert miss["total_usd"] == 5.0
    assert hit["input_usd"] == 0.0  # nothing was left to pay full price for


def test_cache_tokens_come_out_of_the_input_total_not_on_top_of_it():
    """langchain reports `input_tokens` inclusive of the cached slice.

    Adding rather than subtracting would bill the cached half twice.
    """
    cost = pricing.estimate(
        "claude-opus-5", 1_000_000, 0, cache_read_tokens=500_000
    )
    # 500k uncached at $5 + 500k read at $0.50
    assert cost["input_usd"] == 2.5
    assert cost["cache_read_usd"] == 0.25
    assert cost["total_usd"] == 2.75


def test_the_two_write_ttls_are_priced_apart():
    five_min = pricing.estimate(
        "claude-opus-5", 1_000_000, 0, cache_write_tokens=1_000_000
    )
    one_hour = pricing.estimate(
        "claude-opus-5", 1_000_000, 0, cache_write_1h_tokens=1_000_000
    )
    assert five_min["cache_write_usd"] == 6.25  # 1.25x
    assert one_hour["cache_write_usd"] == 10.0  # 2x
    assert one_hour["rate_per_mtok"]["cache_write_1h"] == 10.0


def test_saving_is_reported_against_paying_full_price():
    cost = pricing.estimate("claude-opus-5", 1_000_000, 0, cache_read_tokens=1_000_000)
    assert cost["saved_usd"] == 4.5  # $5.00 uncached vs $0.50 read


def test_a_write_heavy_turn_reports_a_negative_saving():
    """Writing the cache costs MORE than not caching. Reporting that as zero
    would make a cache that never gets read look free."""
    cost = pricing.estimate("claude-opus-5", 1_000_000, 0, cache_write_tokens=1_000_000)
    assert cost["saved_usd"] < 0


def test_google_cache_reads_are_priced_too():
    """Gemini caches implicitly, so hits arrive whether or not we asked.

    The figures are Google's published ones, not a multiple of the input rate.
    These were briefly derived at 0.25x and were wrong by 2.5x; Gemini discounts
    a hit to 0.1x, the same as Anthropic.
    """
    cost = pricing.estimate(
        "google_genai:gemini-2.5-flash", 1_000_000, 0, cache_read_tokens=1_000_000
    )
    assert cost["total_usd"] == 0.03  # $0.30 input -> $0.03 cached
    assert cost["saved_usd"] == 0.27


def test_a_model_with_no_cache_rate_is_billed_at_full_price_not_discounted():
    """Silently guessing a discount would under-report real money."""
    cost = pricing.estimate("deepseek-v4-pro", 1_000_000, 0, cache_read_tokens=1_000_000)
    assert cost["total_usd"] == 0.66  # the plain input rate
    # ...and the run says so, rather than hiding it.
    assert cost["rate_per_mtok"]["cache_read"] == cost["rate_per_mtok"]["input"]
    assert cost["saved_usd"] == 0.0


def test_cache_rates_are_absent_from_a_turn_that_used_no_cache():
    """`rate_per_mtok` records what the figure was priced with, nothing else."""
    cost = pricing.estimate("claude-opus-5", 1000, 1000)
    assert set(cost["rate_per_mtok"]) == {"input", "output"}


def test_totals_carry_the_cache_lines():
    costs = [
        pricing.estimate("claude-opus-5", 1_000_000, 0, cache_read_tokens=1_000_000),
        pricing.estimate("claude-opus-5", 1_000_000, 0, cache_write_tokens=1_000_000),
    ]
    result = pricing.total(costs)
    assert result["cache_read_usd"] == 0.5
    assert result["cache_write_usd"] == 6.25
    assert result["saved_usd"] == round(4.5 + (5.0 - 6.25), 7)


def test_totalling_a_run_stored_before_cache_pricing_does_not_raise():
    legacy = {"currency": "USD", "input_usd": 1.0, "output_usd": 2.0, "total_usd": 3.0}
    result = pricing.total([legacy])
    assert result["total_usd"] == 3.0
    assert result["cache_read_usd"] == 0.0


# ── dated snapshots ──────────────────────────────────────────────────────────
#
# Pinning a snapshot is what you do in production, and it used to report no cost
# at all — `.env.example` even recommended one of these ids.


@pytest.mark.parametrize(
    "pinned,alias",
    [
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("anthropic:claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("gpt-4o-2024-11-20", "gpt-4o"),
        ("openai:gpt-4o-2024-11-20", "gpt-4o"),
    ],
)
def test_dated_snapshots_price_as_their_alias(pinned, alias):
    assert pricing.rate_for(pinned) == pricing.rate_for(alias)
    assert pricing.estimate(pinned, 1_000_000, 0) is not None


def test_a_genuinely_unknown_model_still_returns_none():
    """Stripping a date suffix must not turn every unknown model into a guess."""
    assert pricing.rate_for("mystery-model-20240101") is None
    assert pricing.rate_for("gpt-9o") is None


# ── provider coverage ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "model",
    [
        "openai:gpt-6-luna",
        "gpt-6-luna",
        "openai:gpt-5.6-luna",
        "anthropic:claude-opus-5",
        "google_genai:gemini-2.5-flash",
        "deepseek:deepseek-v4-flash",
    ],
)
def test_the_supported_providers_are_priced(model):
    cost = pricing.estimate(model, 1_000_000, 1_000_000)
    assert cost is not None, f"{model} is missing from pricing.yaml"
    assert cost["total_usd"] > 0


def test_kimi_is_deliberately_unpriced_rather_than_guessed():
    """`unpriced` makes the gap visible; a guessed number would quietly be wrong."""
    assert pricing.estimate("kimi-k2", 1000, 1000) is None
    total = pricing.total([pricing.estimate("kimi-k2", 1000, 1000)])
    assert total["unpriced"] == 1 and total["total_usd"] == 0.0
