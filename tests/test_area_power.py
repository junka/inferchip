"""Tests for the area/power/cost model.

These lock the *relationships* and the calibration against real silicon, not the
absolute numbers (which are +-40% estimates and expected to move).
"""

import numpy as np
import pytest

from model.area_power import (
    N4,
    N5,
    N6,
    N7,
    ChipConfig,
    area_estimate,
    cost_estimate,
    fabric_area_mm2,
    gross_dies_per_wafer,
    power_density_area_mm2,
    power_estimate,
    sram_area_mm2,
    tdp_estimate,
    yield_murphy,
)
from model.area_power_report import main as report_main

NODES = [N7, N6, N5, N4]


# --------------------------------------------------------------------------
# Calibration against shipping silicon -- the most important test here
# --------------------------------------------------------------------------

def test_fabric_density_is_in_the_same_universe_as_real_chips():
    """Groq TSP: 750 TOPS INT8 (14nm, 725mm^2) -> 1.03 TOPS/mm^2 whole die.
    A100: 624 TOPS (N7, 826mm^2) -> 0.76 TOPS/mm^2 whole die.

    Our fabric density is per-mm^2 of fabric only (excludes SRAM/NoC/IO), so it
    may legitimately be 2-4x those. It must never be an order of magnitude above,
    which is what an uncalibrated MAC area produces.
    """
    for node in NODES:
        d = node.tops_per_mm2_fabric()
        assert 1.0 < d < 12.0, f"{node.name}: fabric density {d:.1f} TOPS/mm^2 implausible"


def test_baseline_die_is_a_plausible_large_npu():
    """Real large NPUs land at 300-800 mm^2. 40 mm^2 or 2000 mm^2 means a bug."""
    a = area_estimate(ChipConfig())
    assert 150 < a.die_mm2_padded < 900, f"die {a.die_mm2_padded:.0f} mm^2 implausible"


def test_energy_per_mac_is_plausible():
    """N5-class INT8 MAC energy is ~0.2-0.5 pJ; Groq 14nm measured ~0.8 pJ."""
    assert 0.2 <= N5.e_mac_pj <= 0.45
    assert N5.e_mac_pj < N6.e_mac_pj < N7.e_mac_pj
    assert N5.e_mac_pj > N4.e_mac_pj


# --------------------------------------------------------------------------
# Area relationships
# --------------------------------------------------------------------------

def test_area_floor_takes_max_of_both_constraints():
    cfg = ChipConfig()
    a = area_estimate(cfg)
    assert a.fabric_mm2 == pytest.approx(max(fabric_area_mm2(cfg),
                                             power_density_area_mm2(cfg)))
    assert a.binding in ("MAC count", "power density")
    expected = "MAC count" if fabric_area_mm2(cfg) >= power_density_area_mm2(cfg) else "power density"
    assert a.binding == expected


def test_lower_power_density_never_shrinks_the_die():
    cfg = ChipConfig()
    loose = area_estimate(cfg, w_per_mm2=2.0)
    tight = area_estimate(cfg, w_per_mm2=0.5)
    assert tight.fabric_mm2 >= loose.fabric_mm2


def test_die_is_sum_of_parts_plus_whitespace():
    cfg = ChipConfig()
    a = area_estimate(cfg)
    total = (a.fabric_mm2 + a.l2_sram_mm2 + a.control_mm2
             + a.phy_mm2 + a.misc_mm2)
    assert a.die_mm2 == pytest.approx(total)
    assert a.die_mm2_padded == pytest.approx(a.die_mm2 * cfg.whitespace)


def test_sram_area_scales_linearly():
    cfg = ChipConfig()
    assert sram_area_mm2(cfg, 128) == pytest.approx(2 * sram_area_mm2(cfg, 64))


def test_more_bandwidth_means_a_wider_phy():
    narrow = ChipConfig(bw_gbs=128)
    wide = ChipConfig(bw_gbs=512)
    assert narrow.lpddr_phy_width < wide.lpddr_phy_width
    assert narrow.lpddr_phy_width % 32 == 0
    assert wide.lpddr_phy_width % 32 == 0
    # 256 GB/s at 8533 GT/s/pin lands near 240-256 pins. Kept as the historical
    # reference point: the default moved to 512 GB/s for the 200 tok/s target,
    # and this pins the derivation rather than the current default.
    assert 224 <= ChipConfig(bw_gbs=256.0).lpddr_phy_width <= 288
    # The live default must be the 512 GB/s part.
    assert ChipConfig().lpddr_phy_width == 512


def test_bandwidth_change_moves_die_area():
    """A bandwidth change must show up somewhere (PHY), not silently vanish."""
    a128 = area_estimate(ChipConfig(bw_gbs=128))
    a512 = area_estimate(ChipConfig(bw_gbs=512))
    assert a512.phy_mm2 > a128.phy_mm2


# --------------------------------------------------------------------------
# Power relationships
# --------------------------------------------------------------------------

def test_power_scales_with_utilisation():
    cfg = ChipConfig()
    lo = power_estimate(cfg, 0.2, 200)
    hi = power_estimate(cfg, 0.9, 200)
    assert hi.compute_w > 4 * lo.compute_w
    assert hi.total_w > lo.total_w


def test_zero_utilisation_still_has_leakage_and_dram_is_optional():
    cfg = ChipConfig()
    p = power_estimate(cfg, 0.0, 300)
    assert p.compute_w == 0
    assert p.leakage_w == pytest.approx(300 * cfg.node.leak_w_per_mm2)
    assert p.total_w > 0


def test_leakage_grows_with_die_area():
    cfg = ChipConfig()
    small = power_estimate(cfg, 0.3, 100).leakage_w
    big = power_estimate(cfg, 0.3, 400).leakage_w
    assert big == pytest.approx(4 * small)


def test_total_equals_sum_of_components():
    cfg = ChipConfig()
    p = power_estimate(cfg, 0.5, 300)
    parts = (p.compute_w + p.sram_w + p.dram_w + p.phy_w + p.pcie_w
             + p.clock_w + p.leakage_w)
    assert p.total_w == pytest.approx(parts)


def test_tdp_is_below_peak_burst():
    cfg = ChipConfig()
    a = area_estimate(cfg)
    t = tdp_estimate(cfg, a.die_mm2_padded)
    assert t["tdp_w"] < t["peak_burst_w"]
    assert t["peak_w_per_mm2"] > t["tdp_w_per_mm2"]


def test_dram_power_is_a_real_fraction_of_budget():
    """At 256 GB/s the DRAM+PHY path must not be negligible."""
    cfg = ChipConfig()
    a = area_estimate(cfg)
    p = power_estimate(cfg, cfg.util_sustained, a.die_mm2_padded)
    share = (p.dram_w + p.phy_w) / p.total_w
    assert 0.08 < share < 0.40, f"memory share {share:.0%} implausible"


# --------------------------------------------------------------------------
# DRAM capacity and channel count
# --------------------------------------------------------------------------

def test_default_device_capacity_holds_both_models():
    """128 GB was chosen to fit LLM + DiT (27.3 GB at 4 bit) with room to spare."""
    from model.workload import build_dit, build_moe_llm
    cfg = ChipConfig()
    need = (build_moe_llm().total_params()
            + build_dit().total_params()) * 0.5 / 1e9
    assert need < cfg.dram_gb
    assert cfg.dram_gb == 128.0


def test_channels_agree_with_the_phy_width():
    """Two independent derivations of the channel count must match.

    `dram_channels_needed` works from capacity and bandwidth separately;
    `lpddr_phy_width` works from bandwidth alone. At the design point they
    coincide -- which is exactly why 128 GB cost no extra pins, and it would
    be easy to lose that fact if only one of them existed.
    """
    cfg = ChipConfig()
    assert cfg.dram_channels_needed == cfg.lpddr_phy_width // 64


def test_capacity_forces_channels_past_32gb_per_channel():
    """Above 128 GB the channel count must rise for capacity, not bandwidth."""
    cfg = ChipConfig(dram_gb=256.0)
    assert cfg.dram_channels_needed == 8


def test_channel_count_is_the_max_of_both_constraints():
    """A narrow-bandwidth part with big capacity is still capacity-bound."""
    cfg = ChipConfig(bw_gbs=64.0, dram_gb=128.0)
    assert cfg.dram_channels_needed == 4, (
        "64 GB/s alone needs one channel; 128 GB needs four")
    wide = ChipConfig(bw_gbs=256.0, dram_gb=32.0)
    assert wide.dram_channels_needed == 4, (
        "32 GB fits one channel; 256 GB/s needs four -- bandwidth-bound")


# --------------------------------------------------------------------------
# Yield and cost
# --------------------------------------------------------------------------

def test_dies_per_wafer_matches_known_values():
    """300 mm wafer: ~640 dies at 100 mm^2, ~300 at 200 mm^2, ~160 at 350 mm^2."""
    assert 600 <= gross_dies_per_wafer(100) <= 680
    assert 280 <= gross_dies_per_wafer(200) <= 320
    assert 140 <= gross_dies_per_wafer(350) <= 185


def test_yield_decreases_monotonically_with_area():
    ys = [yield_murphy(a, 0.09) for a in (50, 100, 200, 400)]
    assert all(a > b for a, b in zip(ys, ys[1:]))
    assert 0 < ys[-1] < ys[0] < 1.0


def test_cost_per_die_is_positive_and_reasonable():
    cfg = ChipConfig()
    a = area_estimate(cfg)
    c = cost_estimate(cfg, a.die_mm2_padded)
    assert c.silicon_usd > 0
    assert c.total_usd == pytest.approx(c.silicon_usd + c.package_usd + c.test_usd)
    # A 350mm^2 N5 die should cost $50-300 in silicon, not $5 or $5000.
    assert 50 < c.silicon_usd < 400


def test_smaller_die_is_cheaper():
    cfg = ChipConfig()
    small = cost_estimate(cfg, 100)
    big = cost_estimate(cfg, 400)
    assert small.silicon_usd < big.silicon_usd


# --------------------------------------------------------------------------
# End-to-end report must run
# --------------------------------------------------------------------------

def test_report_runs_clean(capsys):
    assert report_main([]) == 0
    out = capsys.readouterr().out
    assert "Area breakdown" in out
    assert "Power breakdown" in out
    assert "Cost" in out
    assert "binding constraint" in out


def test_report_json_is_valid(capsys):
    import json
    assert report_main(["--json"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out.split("JSON:", 1)[1])
    assert "area" in payload and "tdp" in payload and "cost" in payload
    assert payload["area"]["die_padded"] > 0
