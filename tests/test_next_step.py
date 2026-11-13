"""Tests for the next-step ranking.

The finding to pin: the design is BALANCED -- array, loader and DRAM all land
within a few percent -- so fixing any single constraint moves almost nothing.
"""

from __future__ import annotations

import pytest

from model.next_step import balanced_at, traffic_at


def test_today_is_balanced_and_the_array_barely_wins():
    """All three constraints land near 1,000 -- which is the point.

    At R=1 the array is 1,010, the loader 1,090 and DRAM 1,063: within 8% of
    each other. So the array is technically the limit today, but only just,
    and any single fix just hands the crown to one of the other two.
    """
    r = balanced_at(8, False, 1, rows=1)
    assert r["bound_by"] == "array"
    spread = max(r["array_ceiling"], r["load_ceiling"], r["dram_ceiling"]) \
        / r["result"]
    assert spread < 1.10, "the three constraints should be close together"


def test_widening_the_port_alone_gains_nothing():
    """DRAM is already the limit; a faster loader just waits."""
    narrow = balanced_at(8, False, 1, rows=2)
    wide = balanced_at(8, False, 2, rows=2)
    assert narrow["bound_by"] == "DRAM"
    assert wide["result"] == pytest.approx(narrow["result"], rel=0.02)


def test_multicast_alone_only_moves_the_bottleneck():
    """Removing A duplication makes the loader bind instead of DRAM."""
    r = balanced_at(8, True, 1, rows=2)
    assert r["bound_by"] == "loader"
    assert r["result"] > balanced_at(8, False, 1, rows=2)["result"]


def test_port_plus_multicast_moves_it_but_DRAM_still_binds():
    r = balanced_at(8, True, 2, rows=2)
    assert r["bound_by"] == "DRAM"
    assert r["result"] > 1500


def test_4bit_plus_multicast_reaches_the_array_limit():
    """The only configuration where the array, not memory, is the constraint."""
    r = balanced_at(4, True, 1, rows=2)
    assert r["bound_by"] == "array"
    assert r["result"] == pytest.approx(r["array_ceiling"], rel=0.01)


def test_4bit_doubles_the_k_per_port_cycle():
    """S bytes = 2S nibbles = two k indices -- that is the whole mechanism."""
    assert traffic_at(8, False, 1)["k_per_port_cycle"] == 1
    assert traffic_at(4, False, 1)["k_per_port_cycle"] == 2
    assert traffic_at(4, False, 2)["k_per_port_cycle"] == 4


def test_4bit_halves_dram_without_multicast_too():
    a = traffic_at(8, False, 1)
    b = traffic_at(4, False, 1)
    assert b["dram_gb"] < a["dram_gb"] * 0.8
    assert b["dram_ceiling"] > a["dram_ceiling"] * 1.3


def test_multicast_reduces_dram_bytes():
    a = traffic_at(8, False, 1)
    b = traffic_at(8, True, 1)
    assert b["dram_gb"] < a["dram_gb"]
    assert b["dram_ceiling"] > a["dram_ceiling"]


def test_result_is_never_above_the_array():
    for bits in (4, 8):
        for mc in (False, True):
            for port in (1, 2, 4):
                r = balanced_at(bits, mc, port, rows=2)
                assert r["result"] <= r["array_ceiling"] + 1
