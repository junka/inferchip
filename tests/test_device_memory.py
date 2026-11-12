"""Tests for the device-memory scaling analysis.

Pins the facts that make "1 TB" a different product rather than a parameter:

  * capacity is sold attached to channels, so 1 TB costs 32x the pins
  * the PHY for that is over a quarter of the die
  * one package tops out near 200 GB at any memory type
  * this part needs 27 GB; the rest would idle
"""

from __future__ import annotations

import pytest

from model.device_memory import (
    HBM_GB_PER_STACK, LPDDR_MAX_GB_PER_CHANNEL, RETICLE_MM2,
    capacity_drivers, hbm_scaling, lpddr_scaling, package_ceiling,
)


def test_channels_scale_with_capacity_past_32gb():
    """Beyond one channel's 32 GB cap, each doubling of capacity doubles pins."""
    a = lpddr_scaling(128)
    b = lpddr_scaling(256)
    assert b.pins == 2 * a.pins
    assert b.phy_mm2 == pytest.approx(2 * a.phy_mm2)


def test_capacity_alone_needs_fewer_channels_than_bandwidth():
    """The distinction that matters: capacity and bandwidth want different pins.

    24 GB needs one channel for capacity; 256 GB/s needs four; the decided
    512 GB/s needs eight. A part sized for capacity alone would be badly
    under-provisioned for decode.
    """
    from model.area_power import ChipConfig
    cfg = ChipConfig()
    o24 = lpddr_scaling(24, bandwidth_gbs=cfg.bw_gbs)
    o24_at256 = lpddr_scaling(24, bandwidth_gbs=256.0)
    assert o24.pins == 512, "the decided part is 512 GB/s = 8 channels"
    assert o24_at256.pins == 256, "256 GB/s is 4 channels"
    assert "bandwidth" in o24.note


def test_capacity_takes_over_above_128gb():
    from model.area_power import ChipConfig
    cfg = ChipConfig()
    o = lpddr_scaling(256, bandwidth_gbs=cfg.bw_gbs)
    assert "capacity" in o.note
    assert o.pins > 256


def test_1tb_lpddr_consumes_a_quarter_of_the_die():
    """The PHY cost is what makes it unviable, not the DRAM price."""
    o = lpddr_scaling(1024)
    assert o.pins >= 2048
    assert o.phy_mm2 > 80, "PHY should be ~90 mm2"
    assert "expensive" in o.feasible or "not viable" in o.feasible


def test_small_capacities_are_cheap():
    """Up to ~128 GB the PHY is a rounding error -- this is the sane range."""
    for cap in (24, 32, 64, 128):
        o = lpddr_scaling(cap)
        assert o.phy_mm2 < 15, f"{cap} GB should need little PHY area"


def test_lpddr_per_channel_cap_is_32gb():
    """If the cap were larger, 1 TB would be cheaper -- so pin the assumption."""
    assert LPDDR_MAX_GB_PER_CHANNEL == 32.0


def test_one_package_tops_out_near_200_gb():
    """At any memory type, ~192 GB is the single-package ceiling."""
    pc = package_ceiling()
    assert 150 <= pc["practical_ceiling_gb"] <= 250


def test_hbm_1tb_needs_many_stacks():
    o = hbm_scaling(1024)
    expected = int(-(-1024 // HBM_GB_PER_STACK))
    assert o.packages == expected
    assert o.packages >= 40
    assert "multi-reticle" in o.feasible or "bridge" in o.feasible


def test_hbm_bandwidth_is_wildly_excessive_here():
    """1 TB of HBM brings 50 TB/s to a machine that reads 256 GB/s."""
    o = hbm_scaling(1024)
    assert o.bandwidth_tbs > 40


def test_reticle_is_the_physical_limit():
    assert RETICLE_MM2 == pytest.approx(858.0)
    stacks_per_reticle = RETICLE_MM2 / 2 / 121.0
    assert 3 <= stacks_per_reticle <= 4


def test_this_part_needs_a_small_fraction_of_1tb():
    rows = capacity_drivers()
    this_part = rows[0]
    assert this_part["gb"] < 40
    assert this_part["pct_of_1tb"] < 5


def test_capacity_does_not_buy_inference_speed():
    """The argument for 1 TB has to be residency or context, never speed."""
    rows = capacity_drivers()
    # A 1T-param model at 8 bit is what fills 1 TB; nothing smaller comes close.
    assert rows[-1]["pct_of_1tb"] > 90
    assert rows[0]["pct_of_1tb"] < 5
