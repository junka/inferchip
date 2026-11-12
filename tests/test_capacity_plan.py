"""Tests for the 128 GB capacity decision.

Pins the two claims that matter and are easy to get wrong:

  * 128 GB is the capacity ceiling of the existing pin count (no new PHY)
  * capacity does not move the decode-rate wall -- only active params do
"""

from __future__ import annotations

import pytest

from model.capacity_plan import (
    CURRENT_CHANNELS, DECIDED_GB, context_ceiling, decode_rate,
    expert_access_pattern, larger_model_table, model_fit,
)
from model.device_memory import LPDDR_MAX_GB_PER_CHANNEL


def test_128gb_is_exactly_the_channel_capacity_ceiling():
    """4 channels x 32 GB = 128 GB. The decision costs no new pins."""
    assert CURRENT_CHANNELS * LPDDR_MAX_GB_PER_CHANNEL == DECIDED_GB


def test_decode_rate_is_bandwidth_over_active_bytes():
    """The formula that makes capacity and speed independent."""
    # 4 B active params at 4 bit = 2 GB per token; 256 GB/s -> 128 tok/s
    assert decode_rate(4.0, weight_bits=4.0) == pytest.approx(128.0, rel=1e-6)


def test_decode_rate_falls_linearly_with_active_params():
    assert decode_rate(8.0, 4.0) == pytest.approx(decode_rate(4.0, 4.0) / 2)


def test_decode_rate_rises_linearly_with_bandwidth():
    assert decode_rate(4.0, 4.0, dram_gbs=512.0) == pytest.approx(
        2 * decode_rate(4.0, 4.0, dram_gbs=256.0))


def test_bigger_model_fits_but_does_not_run_faster():
    """The point of the whole analysis, as an assertion.

    A 128B dense model fits in 128 GB and decodes at about 4 tok/s. The
    capacity is sufficient and irrelevant -- bandwidth is the wall.
    """
    dense = model_fit(128.0, 128.0, name="128B dense")
    assert dense.fits, "128B dense at 4 bit should fit"
    assert dense.tok_per_s < 10, "and should be unusably slow"
    assert dense.usable == "no"


def test_moe_scales_capacity_without_losing_speed():
    """Total params grow, active stay flat, rate holds."""
    small = model_fit(128.0, 20.0)
    big = model_fit(256.0, 20.0)
    assert small.fits and big.fits
    assert small.tok_per_s == pytest.approx(big.tok_per_s)


def test_moe_beyond_capacity_fails_on_capacity_not_speed():
    """400B MoE with 20B active runs fine -- but does not fit 128 GB."""
    r = model_fit(400.0, 20.0)
    assert not r.fits
    assert r.tok_per_s > 20, "the rate is fine; only the footprint is not"


def test_larger_model_table_covers_both_regimes():
    rows = larger_model_table()
    kinds = {r["kind"] for r in rows}
    assert kinds == {"MoE", "dense"}
    # Every dense row that fits must be slower than every MoE row that fits.
    dense_fits = [r["tok_per_s"] for r in rows
                  if r["kind"] == "dense" and r["fits"]]
    moe_fits = [r["tok_per_s"] for r in rows
                if r["kind"] == "MoE" and r["fits"]]
    assert max(dense_fits) < min(moe_fits)


def test_long_context_is_bounded_by_the_shared_budget():
    """KV and weights compete for the same 128 GB."""
    rows = {r["ctx"]: r for r in context_ceiling()}
    assert rows[8192]["fits"]
    assert not rows[1048576]["fits"], "1M tokens should not fit"


def test_context_slows_decode_as_it_fills():
    """Attention reads the whole KV cache every token."""
    rows = context_ceiling()
    rates = [r["tok_per_s"] for r in rows if r["fits"]]
    assert rates == sorted(rates, reverse=True), (
        "decode rate should fall monotonically with context")
    assert rates[-1] < rates[0] / 5


def test_expert_slices_are_large_enough_that_scatter_is_cheap():
    """2.8 MB per expert per layer is far above a DRAM page."""
    ep = expert_access_pattern()
    assert ep["per_expert_per_layer_mb"] > 1.0
    assert ep["scatter_is_free"]
    assert ep["times_a_dram_page"] > 100


def test_expert_region_count_is_layers_times_top_k():
    """A token opens one region per (layer, chosen expert)."""
    from model.workload import build_moe_llm
    c = build_moe_llm().cfg
    ep = expert_access_pattern()
    assert ep["regions_per_token"] == c.n_layers * c.top_k
    assert ep["regions_per_token"] == 48 * 8
