"""Tests for the competitive comparison against B300.

These pin the *framing* as much as the numbers, because the framing is what
makes the comparison honest:

  * both parts on the same model (no side picks a flattering workload)
  * decode gap equals the bandwidth ratio, because decode is pure bandwidth
  * we win on cost per tok/s, not on absolute speed
  * 128 GB of HBM is viable -- the option the first analysis missed
"""

from __future__ import annotations

import pytest

from model.competitive import (
    B300, cost_per_throughput, decode_rate, hbm_at_our_capacity, our_part,
    same_model_comparison,
)


def test_reference_numbers_are_the_published_ones():
    """If these drift, the comparison is against the wrong part."""
    assert B300["bandwidth_tbs"] == 8.0
    assert B300["hbm_gb"] == 288.0
    assert B300["fp8_dense_tflops"] == 7000.0


def test_decode_rate_is_pure_bandwidth():
    """Twice the bandwidth is twice the tokens, at any model size."""
    a = decode_rate(4.21, 4.0, 0.512)
    b = decode_rate(4.21, 4.0, 1.024)
    assert b == pytest.approx(2 * a)


def test_ours_on_our_own_model_hits_the_decided_target():
    """243 tok/s on the 38B MoE, which is why 512 GB/s was chosen."""
    r = decode_rate(4.21, 4.0, 0.512)
    assert 235 < r < 250


def test_b300_is_about_15x_on_the_same_model():
    """8 TB/s vs 512 GB/s -- the gap is exactly the bandwidth ratio."""
    r = same_model_comparison()[0]
    assert r["ratio"] == pytest.approx(8.0 / 0.512, rel=0.01)
    assert r["b300_tps"] / r["ours_tps"] > 14


def test_gap_is_constant_across_model_sizes():
    """Because both are bandwidth-bound, the ratio does not depend on the model.

    This is worth pinning: it means the deficit is a fixed property of the
    memory interface, not something a model choice can hide.
    """
    ratios = [r["ratio"] for r in same_model_comparison()]
    assert max(ratios) - min(ratios) < 0.01


def test_we_win_on_cost_per_token():
    """The actual business case, and the only axis where LPDDR5X wins."""
    cp = cost_per_throughput()
    ours = next(v for k, v in cp.items() if k.startswith("ours"))
    b300 = next(v for k, v in cp.items() if k.startswith("B300"))
    assert ours["usd"] < b300["usd"] / 20
    assert ours["usd_per_tps"] < b300["usd_per_tps"]


def test_tps_per_watt_does_not_favour_us():
    """Honest check: B300 is more efficient per watt despite 8x the TDP.

    Being cheaper per token and being more efficient per watt are different
    claims. This part loses the second one, and saying otherwise would be
    dishonest.
    """
    cp = cost_per_throughput()
    ours = next(v for k, v in cp.items() if k.startswith("ours"))
    b300 = next(v for k, v in cp.items() if k.startswith("B300"))
    assert b300["tps_per_w"] > ours["tps_per_w"]


def test_128gb_of_hbm_needs_only_six_stacks():
    """The option the first analysis missed -- true at 128 GB, not at 1 TB."""
    h = hbm_at_our_capacity()
    assert h["stacks"] == 6
    assert h["capacity_gb"] == 144.0


def test_128gb_of_hbm_is_viable_on_a_real_interposer():
    """Area-wise it fits in ~2 reticles -- which B200-class parts already build.

    Note what this does NOT say: `viable_by_area` is an area check, and an
    area check is not a package-class answer. Six 11 mm stacks plus a die span
    more than one reticle's WIDTH, so the part is stitched even though its
    area fits -- see `floorplan_fits_one_reticle` and docs/hbm4-design-point.md
    section 1c. The assertion below is deliberately about area only, and named
    that way, because the previous name (`viable`) implied more than it checked.
    """
    h = hbm_at_our_capacity()
    assert h["viable_by_area"]
    assert h["reticles_by_area"] <= 2.0


def test_hbm_at_128gb_is_14x_the_lpddr_bandwidth():
    h = hbm_at_our_capacity()
    ours = our_part()
    assert h["tb_s"] / ours.bandwidth_tbs == pytest.approx(14.1, abs=0.2)


def test_hbm_costs_much_more_than_lpddr():
    """The tradeoff is real: 14x bandwidth for ~19x the DRAM cost."""
    h = hbm_at_our_capacity()
    lpddr_usd = 128 * 4.0
    assert h["dram_usd"] > 15 * lpddr_usd


def test_hbm_would_close_most_of_the_decode_gap():
    """90% of B300's bandwidth means the decode gap nearly disappears.

    Not our LPDDR part -- the HBM option. That is the whole point of the
    finding: the deficit is a memory-interface choice, not a property of the
    design.
    """
    h = hbm_at_our_capacity()
    hbm_tps = decode_rate(4.21, 4.0, h["tb_s"])
    b300_tps = decode_rate(4.21, 4.0, 8.0)
    assert hbm_tps / b300_tps > 0.85
