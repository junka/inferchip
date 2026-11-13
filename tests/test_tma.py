"""Tests for the TMA-style load analysis.

Two claims to pin, and the second is the one that reframed the whole
bottleneck question:

  * widening the load port unlocks the R=2 split (1,090 -> 1,882 tok/s)
  * A is fetched once per array, 28 times over -- and that duplication, not
    the port width, is what caps decode
"""

from __future__ import annotations

import pytest

from model.tma import (
    DRAM_CEILING_TPS, compute_cycles, loader_cycles, sweep_load_width,
    tma_properties,
)


def test_loader_moves_one_index_per_cycle_by_default():
    """The baseline this whole discussion is about."""
    assert loader_cycles(1) > loader_cycles(2)
    assert loader_cycles(2) == pytest.approx(loader_cycles(1) / 2)


def test_doubling_the_load_width_unlocks_r2():
    """The core TMA-lite claim."""
    rows = {o.k_per_cycle: o for o in sweep_load_width()}
    assert rows[1].r2_sustained < 1200
    assert rows[2].r2_sustained > 1700
    assert rows[1].bound_by == "loader"
    assert rows[2].bound_by == "compute"


def test_more_width_past_two_buys_nothing_for_r2():
    """R=2 becomes compute-bound at 1,882; extra port width is wasted."""
    rows = {o.k_per_cycle: o for o in sweep_load_width()}
    assert rows[2].r2_sustained == pytest.approx(rows[4].r2_sustained)
    assert rows[4].r2_sustained == pytest.approx(rows[8].r2_sustained)


def test_wider_port_helps_r4_more_than_r2():
    """R=4 has more compute headroom, so it rewards the wider loader."""
    rows = {o.k_per_cycle: o for o in sweep_load_width()}
    assert rows[4].r4_sustained > rows[4].r2_sustained


def test_dram_ceiling_caps_every_configuration():
    for o in sweep_load_width():
        assert o.r2_sustained <= DRAM_CEILING_TPS + 1


def test_compute_cycles_fall_with_split():
    assert compute_cycles(2) < compute_cycles(1)
    assert compute_cycles(4) < compute_cycles(2)


def test_tma_has_four_properties():
    props = tma_properties()
    assert len(props) == 4
    names = " ".join(p["property"] for p in props)
    assert "wider bursts" in names
    assert "asynchronous" in names
    assert "bulk addressing" in names
    assert "multicast" in names


def test_two_of_four_properties_do_not_apply():
    """async copy and bulk addressing buy nothing here -- say so explicitly."""
    props = {p["property"]: p for p in tma_properties()}
    async_prop = next(v for k, v in props.items() if "asynchronous" in k)
    addr_prop = next(v for k, v in props.items() if "bulk addressing" in k)
    assert "done" in async_prop["applies"]
    assert "not the bottleneck" in addr_prop["applies"]
