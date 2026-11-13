"""Tests for the memory technology ladder.

The point of these is to pin the *shape* of the answer: HBM4 is a real step but
not a new regime, nothing off-package beats it at 128 GB, and on-die SRAM is
not in the same contest.
"""

from __future__ import annotations

import pytest

from model.memory_ladder import LADDER, at_capacity, next_step


def test_ladder_is_ordered_by_bandwidth_per_device():
    """Higher entries should not be slower; that is what makes it a ladder.

    Non-strict because HBM4 and HBM4 16-high share the same 2048-bit
    interface -- 16-high buys capacity, not bandwidth. It is still a step up
    the ladder in the dimension that matters for a given design.
    """
    off_die = [t for t in LADDER if not t.on_die]
    for faster, slower in zip(off_die, off_die[1:]):
        assert faster.tb_s_per_device >= slower.tb_s_per_device


def test_hbm4_is_the_fastest_off_package_technology():
    off = [t for t in LADDER if not t.on_die]
    assert off[0].name.startswith("HBM4")


def test_hbm4_bandwidth_step_is_under_2x():
    """A real step, not a regime change -- the framing depends on this."""
    n = next_step()
    assert 1.5 < n["bandwidth_gain"] < 2.0


def test_hbm4_needs_four_stacks_for_128gb():
    n = next_step()
    assert n["stacks_for_128gb"] == pytest.approx(3.56, abs=0.1)


def test_devices_round_up_not_down():
    """5.33 stacks does not hold 128 GB; this was a real bug.

    Float division reported 5 HBM3e stacks and understated the package.
    """
    rows = {r["name"]: r for r in at_capacity()}
    assert rows["HBM3e"]["devices"] == 6
    assert rows["HBM4"]["devices"] == 4


def test_hbm4_at_128gb_matches_b300_bandwidth():
    """8.2 TB/s against B300's 8 -- bandwidth parity is reachable."""
    rows = {r["name"]: r for r in at_capacity()}
    assert rows["HBM4"]["tb_s"] == pytest.approx(8.2, abs=0.2)


def test_hbm3e_at_128gb_is_about_seven_tbs():
    rows = {r["name"]: r for r in at_capacity()}
    assert rows["HBM3e"]["tb_s"] == pytest.approx(7.2, abs=0.1)


def test_gddr7_offers_mid_bandwidth():
    """Between LPDDR and HBM -- a real middle option."""
    rows = {r["name"]: r for r in at_capacity()}
    assert rows["LPDDR5X"]["tb_s"] < 1.0
    assert 3.0 < rows["GDDR7"]["tb_s"] < 7.0
    assert rows["HBM3e"]["tb_s"] > rows["GDDR7"]["tb_s"]


def test_gddr7_needs_many_more_devices_than_hbm():
    """Bandwidth is comparable but the package is not: 43 devices vs 6."""
    rows = {r["name"]: r for r in at_capacity()}
    assert rows["GDDR7"]["devices"] == 43
    assert rows["GDDR7"]["devices"] > 5 * rows["HBM3e"]["devices"]


def test_on_die_sram_does_not_report_a_bandwidth():
    """Scaling L2 density across 32,000 mm2 gives a meaningless number."""
    rows = {r["name"]: r for r in at_capacity()}
    on_die = next(r for r in rows.values() if r["on_die"])
    assert on_die["tb_s"] is None
    assert on_die["devices"] is None


def test_on_die_sram_cannot_hold_128gb():
    """37 reticles of SRAM -- it is the level above HBM, not a substitute."""
    rows = {r["name"]: r for r in at_capacity()}
    on_die = next(r for r in rows.values() if r["on_die"])
    assert on_die["reticles"] > 20
    assert not on_die["holds_capacity"]


def test_off_package_technologies_all_hold_the_capacity():
    for r in at_capacity():
        if not r["on_die"]:
            assert r["holds_capacity"]


def test_energy_to_sustain_target_favours_hbm():
    """HBM's short wires make it the cheapest per bit moved."""
    rows = {r["name"]: r for r in at_capacity() if not r["on_die"]}
    assert rows["HBM4"]["energy_w_at_target"] < rows["GDDR7"]["energy_w_at_target"]
    assert rows["HBM4"]["energy_w_at_target"] < rows["LPDDR5X"]["energy_w_at_target"]
