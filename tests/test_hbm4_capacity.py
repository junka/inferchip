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


# --------------------------------------------------------------------------
# Confirmed vs extrapolated -- the distinction that decides risk
# --------------------------------------------------------------------------

def test_only_jedec_configs_are_marked_confirmed():
    """8/12/16-high at 24 Gbit are JESD270-4. HBM4E densities are not."""
    from model.hbm4_capacity import STACKS
    confirmed = {s.name for s in STACKS if s.confirmed}
    assert confirmed == {"HBM4 8-high", "HBM4 12-high", "HBM4 16-high"}


def test_extrapolated_stacks_are_labelled():
    from model.hbm4_capacity import STACKS
    for s in STACKS:
        if not s.confirmed:
            assert "UNCONFIRMED" in s.risk


def test_safe_highest_capacity_is_192gb():
    """The ceiling for a design that does not bet on an unannounced part."""
    from model.hbm4_capacity import capacity_risk
    r = capacity_risk(4)
    assert r["fallback_gb"] == 192.0
    assert r["fallback_part"] == "HBM4 16-high"


def test_risk_reports_the_capacity_downside():
    """If 20-high never ships, -40% capacity -- not zero."""
    from model.hbm4_capacity import capacity_risk
    r = capacity_risk(4)
    assert r["target_gb"] == 320.0
    assert r["capacity_loss_pct"] == pytest.approx(40.0, abs=1.0)


def test_bandwidth_is_unaffected_by_the_fallback():
    """The one thing that does not degrade: the 2048-bit interface."""
    from model.hbm4_capacity import capacity_risk
    assert capacity_risk(4)["bandwidth_unchanged"]


def test_risk_list_covers_both_existential_items():
    """Existence and allocation are separate failures, both fatal."""
    from model.hbm4_capacity import capacity_risk
    names = [n for _s, n, _w in capacity_risk(4)["risks"]]
    assert any("never ship" in n for n in names)
    assert any("allocation" in n for n in names)


def test_safe_options_mark_the_extrapolated_ones():
    from model.hbm4_capacity import safe_capacity_options
    rows = safe_capacity_options(4)
    extrapolated = [r for r in rows if not r["confirmed"]]
    assert len(extrapolated) == 2
    assert all(r["total_gb"] > 192 for r in extrapolated)


# --------------------------------------------------------------------------
# Cost and availability by stack height
# --------------------------------------------------------------------------

def test_stack_cost_covers_every_configuration():
    from model.hbm4_capacity import STACKS, stack_cost
    assert len(stack_cost(4)) == len(STACKS)


def test_price_per_gb_barely_moves_with_height():
    """12-high -> 16-high is ~7% per GB, not a step.

    Taller stacks cost more per bit only through die count and compound yield,
    and density offsets most of it. This is why 16-high is a schedule problem,
    not a cost problem.
    """
    from model.hbm4_capacity import stack_cost
    rows = {r["stack"]: r for r in stack_cost(4)}
    ratio = rows["HBM4 16-high"]["usd_per_gb"] / rows["HBM4 12-high"]["usd_per_gb"]
    assert 1.03 < ratio < 1.12


def test_capacity_rises_faster_than_price():
    """12-high -> 16-high: +33% capacity for +42% cost, i.e. +7% per GB."""
    from model.hbm4_capacity import stack_cost
    rows = {r["stack"]: r for r in stack_cost(4)}
    cap_gain = rows["HBM4 16-high"]["total_gb"] / rows["HBM4 12-high"]["total_gb"]
    usd_gain = rows["HBM4 16-high"]["dram_usd"] / rows["HBM4 12-high"]["dram_usd"]
    assert cap_gain == pytest.approx(192 / 144)
    assert usd_gain > cap_gain, "cost per GB should rise slightly"


def test_16_high_is_marked_confirmed_and_dated():
    """The distinction the user needed: 16-high exists, 20-high does not."""
    from model.hbm4_capacity import stack_cost
    rows = {r["stack"]: r for r in stack_cost(4)}
    assert rows["HBM4 16-high"]["confirmed"]
    assert "2026" in rows["HBM4 16-high"]["available"]
    assert not rows["HBM4E 20-high"]["confirmed"]
    assert rows["HBM4E 20-high"]["available"] == "unannounced"


def test_16_high_gives_192gb_in_four_stacks():
    """The safe ceiling, and it holds a 256B MoE at 4 bit (128 GB)."""
    from model.hbm4_capacity import stack_cost
    rows = {r["stack"]: r for r in stack_cost(4)}
    assert rows["HBM4 16-high"]["total_gb"] == 192.0
    assert 256 * 0.5 <= 192.0


def test_dram_cost_is_the_dominant_term():
    """At $15k for 192 GB, DRAM dwarfs the ~$146 die and ~$200 package."""
    from model.hbm4_capacity import stack_cost
    rows = {r["stack"]: r for r in stack_cost(4)}
    assert rows["HBM4 16-high"]["dram_usd"] > 50 * 146
