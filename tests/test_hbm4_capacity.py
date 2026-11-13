"""Tests for the HBM4 capacity question.

The claims to pin:
  * capacity scales with stack DENSITY at fixed PHY count (the cheap lever)
  * adding stacks hits a die-perimeter wall (the expensive lever)
  * bandwidth does not increase with capacity -- it is set by the interface
"""

from __future__ import annotations

import pytest

from model.hbm4_capacity import (
    STACKS, capacity_options, die_edge_budget, two_levers,
)


def test_stack_capacities_match_jedec_configs():
    """8/12/16-high at 24 Gbit, then 32 Gbit dies."""
    by_name = {s.name: s.gb for s in STACKS}
    assert by_name["HBM4 8-high"] == 24.0
    assert by_name["HBM4 12-high"] == 36.0
    assert by_name["HBM4 16-high"] == 48.0
    assert by_name["HBM4E 16-high"] == 64.0
    assert by_name["HBM4E 20-high"] == 80.0


def test_density_is_the_cheap_lever():
    """Same 4 stacks, 2.2x the capacity, no package change."""
    lv = two_levers()
    assert lv["density_gain"] == pytest.approx(80 / 36, abs=0.05)
    assert lv["dense_gb"] >= 2 * lv["baseline_gb"]


def test_bandwidth_does_not_scale_with_capacity():
    """HBM4's 2 TB/s per stack is set by the 2048-bit interface, not density.

    This is what makes extra capacity 'free' in performance terms -- it costs
    money, not bandwidth.
    """
    rows = capacity_options(4)
    assert len({r["tb_s"] for r in rows}) == 1
    assert rows[0]["tb_s"] == pytest.approx(8.192, abs=0.01)


def test_capacity_scales_linearly_with_stack_count():
    four = capacity_options(4)
    eight = capacity_options(8)
    for a, b in zip(four, eight):
        assert b["total_gb"] == pytest.approx(2 * a["total_gb"])


def test_edge_budget_is_a_band_not_a_point():
    """The honest answer: this is an area argument, not a floorplan."""
    e = die_edge_budget()
    assert e["max_stacks_pessimistic"] < e["max_stacks_optimistic"]
    assert e["max_stacks_pessimistic"] < 2
    assert e["max_stacks_optimistic"] > 3


def test_h100_scaling_agrees_with_our_stack_count():
    """H100 hosts 5 x 1024-bit stacks on 115 mm. Scaled to our die: ~3.

    That is consistent with the 4-stack design point, which is the check that
    the band is not nonsense.
    """
    e = die_edge_budget()
    assert 2.5 < e["scaled_from_h100"] < 4.0


def test_4_stacks_is_at_the_edge_budget():
    """Every shipping HBM part uses 4-8 stacks on one or two dies."""
    lv = two_levers(4)
    assert lv["edge_budget_optimistic"] >= 3.5
    assert lv["edge_budget_pessimistic"] <= 2


def test_doubling_by_stacks_needs_double_the_perimeter():
    """The expensive lever: it is a bigger die or a second one."""
    lv = two_levers(4)
    assert lv["extra_phys_for_2x"] == 4


def test_reachable_caps_at_a_few_hundred_gb_on_one_die():
    """Beyond ~320 GB needs a second die, which is a different product."""
    top = max(r["total_gb"] for r in capacity_options(4))
    assert top == 320.0
    # 8 stacks would need roughly double the perimeter.
    assert max(r["total_gb"] for r in capacity_options(8)) == 640.0


def test_128gb_is_not_the_maximum():
    """The whole point: 128 GB is a choice, not a ceiling."""
    options = [r["total_gb"] for r in capacity_options(4)]
    assert max(options) > 2 * 128
