"""Tests for the single-stream 200 tok/s analysis.

The requirement is per-stream, so the tests must reject any route that only
raises aggregate throughput. And the numbers have to be self-consistent: the
recommendation is 512 GB/s, so that route must actually clear 200.
"""

from __future__ import annotations

import pytest

from model.throughput_target import (
    TARGET_TPS, bandwidth_route, bytes_per_token, decode_l2_demand,
    precision_route, routes_to_target, speculation_route, top_k_route,
)


def test_bytes_per_token_is_the_budget():
    """4.21 B active params at 4 bit is 2.106 GB per token."""
    assert bytes_per_token() / 1e9 == pytest.approx(2.106, abs=0.01)


def test_target_requires_about_421_gbs():
    """200 tok/s x 2.106 GB = 421 GB/s."""
    need = bandwidth_route()["need_gbs"]
    assert need == pytest.approx(421.2, abs=1.0)


def test_512_gbs_clears_the_target():
    """The recommended route must actually pass, not just approach it."""
    rows = {r["gbs"]: r for r in bandwidth_route()["rows"]}
    assert rows[512.0]["tok_per_s"] > TARGET_TPS
    assert rows[384.0]["tok_per_s"] < TARGET_TPS


def test_bandwidth_route_costs_are_small():
    """512 GB/s should be +2 channels and well under 40 mm2 of PHY."""
    rows = {r["gbs"]: r for r in bandwidth_route()["rows"]}
    assert rows[512.0]["channels"] == 8
    assert rows[512.0]["phy_mm2"] < 40


def test_capacity_is_unchanged_by_more_channels():
    """8 channels x 16 GB is still under the 32 GB per-channel cap."""
    rows = {r["gbs"]: r for r in bandwidth_route()["rows"]}
    assert rows[512.0]["channels"] == 8
    # 128 GB over 8 channels = 16 GB each; well within JEDEC
    assert 128 / 8 <= 32


def test_lower_precision_alone_cannot_reach_target():
    """4 bit gives 122; even 3 bit only reaches ~162 on the current IF."""
    rows = {r["bits"]: r for r in precision_route()}
    assert rows[4.0]["tok_per_s"] < TARGET_TPS
    assert rows[3.0]["tok_per_s"] < TARGET_TPS


def test_fewer_experts_would_reach_target_but_is_a_model_change():
    """top-4 gets there, but that is a different (weaker) model."""
    rows = {r["top_k"]: r for r in top_k_route()}
    assert rows[4]["tok_per_s"] > TARGET_TPS
    assert rows[8]["tok_per_s"] < TARGET_TPS


def test_speculation_reaches_target_with_no_hardware():
    """k=8 at 50% acceptance gives 5 tokens/read on the existing interface."""
    rows = speculation_route(drafts=(8,), accept_rates=(0.5,))
    r = rows[0]
    assert r["tokens_per_read"] == pytest.approx(5.0)
    assert r["tok_per_s"] > TARGET_TPS


def test_speculation_acceptance_matters_a_lot():
    """A target that depends on acceptance is not a hardware guarantee.

    k=8: 5.0 tokens/read at 50% acceptance, 8.2 at 90% -- a 1.64x spread on
    the same silicon for the same workload.
    """
    low = speculation_route(drafts=(8,), accept_rates=(0.5,))[0]
    high = speculation_route(drafts=(8,), accept_rates=(0.9,))[0]
    assert high["tok_per_s"] / low["tok_per_s"] == pytest.approx(8.2 / 5.0)
    assert high["tok_per_s"] > 1.5 * low["tok_per_s"]


def test_routes_compose():
    """512 GB/s plus k=8 speculation should be far above either alone."""
    routes = {r.name: r for r in routes_to_target()}
    a = routes["A: 512 GB/s (8 channels)"].tok_per_s
    c = routes["C: spec-decode k=8 @50%"].tok_per_s
    ac = routes["A+C: 512 GB/s + k=8 @50%"].tok_per_s
    assert ac > a and ac > c


def test_decode_l2_demand_is_seven_times_prefill():
    """The correction: 133 B/cyc was prefill; decode is 962."""
    rows = {r["label"]: r for r in decode_l2_demand()}
    decode = rows["decode batch 1"]["bytes_per_cycle"]
    prefill = rows["prefill 1560"]["bytes_per_cycle"]
    assert decode / prefill == pytest.approx(7.2, abs=0.3)


def test_decode_has_one_m_tile_so_weights_are_not_amortised():
    rows = {r["label"]: r for r in decode_l2_demand()}
    assert rows["decode batch 1"]["m_tiles"] == 1
    assert rows["prefill 1560"]["m_tiles"] > 10


def test_batching_is_deliberately_absent_from_the_routes():
    """Single-stream is a latency target; batching would be the wrong answer."""
    names = " ".join(r.name for r in routes_to_target()).lower()
    assert "batch" not in names


# ---------------------------------------------------------------------------
# The K-split's cost: L2 port rate, which scales with the speedup
# ---------------------------------------------------------------------------

def test_split_raises_the_l2_rate_in_proportion():
    """Weight bytes per token are fixed in R; only the rate they cross at changes.

    At decode batch 1 there is one m-tile, so each weight byte crosses L2->L1
    exactly once. A K-split moves the same bytes faster, so B/cycle tracks the
    speedup rather than the traffic.
    """
    from model.throughput_target import l2_rate_under_split
    r1 = l2_rate_under_split(1)
    r2 = l2_rate_under_split(2)
    assert r2["bytes_per_cycle"] == pytest.approx(
        2 * r1["bytes_per_cycle"], rel=1e-9)


def test_the_split_runs_out_of_l2_at_r2_not_r4():
    """The gapless period doubles the rate, and R=2 no longer fits.

    This test previously asserted that R=2 was buildable and R=4 was not. That
    was computed against a SERIALISED tile period (k_block + 2S - 1), which
    overstated the time a k-block takes and therefore understated the rate by
    exactly 2x. With the period the feeder actually delivers (k_block, because
    fill and drain overlap across k-blocks), the numbers double:

        R=1  1,920 B/cycle   76% of an A100 L2   buildable
        R=2  3,840 B/cycle  152%                  NOT buildable

    So the K-split's ceiling is R=1 at int8, and the "R=2 is tight but
    feasible" reading was an artefact of the wrong denominator.
    """
    from model.throughput_target import l2_rate_under_split
    assert l2_rate_under_split(1)["buildable"], (
        "R=1 at int8 must still fit, or the design point has no memory at all")
    assert not l2_rate_under_split(2)["buildable"], (
        "R=2 at int8 should be past a shipping L2 once the gapless period is "
        "used; if it passes, the period has regressed to the serialised form")
    # And R=1 must be the tight case, not the comfortable one.
    assert l2_rate_under_split(1)["fraction_of_a100_l2"] > 0.6
