"""Tests for the HBM4E design point and its consequence.

The finding to pin: moving to 8.2 TB/s flips the decode bottleneck from DRAM
to the array, and more arrays does not fix it at batch 1.
"""

from __future__ import annotations

import pytest

from model.hbm4_design_point import (
    HBM4E, array_ceiling, bottleneck, decode_ceiling, design_point_summary,
    memory_power_by_workload,
)


def test_design_point_is_the_decided_one():
    assert HBM4E["capacity_gb"] == 256.0
    assert HBM4E["bandwidth_tbs"] == 8.2
    assert HBM4E["stacks"] == 4


def test_hbm4e_is_marked_unconfirmed():
    """It is an extrapolated part; the design target should say so."""
    assert not HBM4E["confirmed"]


def test_dram_ceiling_is_about_3900_tps():
    assert decode_ceiling() == pytest.approx(3895, rel=0.03)


def test_dram_ceiling_scales_with_bandwidth():
    a = decode_ceiling(bandwidth_tbs=8.2)
    b = decode_ceiling(bandwidth_tbs=4.1)
    assert a == pytest.approx(2 * b)


def test_array_ceiling_at_batch1_is_about_910():
    """The array, not DRAM, is the limit at batch 1.

    Was 974 before the per-tile first-block fill was measured in RTL. That fill
    is 6.6% of decode compute, so 974 was optimistic by exactly that factor --
    the test moved rather than the claim. See docs/tile-seq.md section 4.
    """
    assert array_ceiling(batch=1) == pytest.approx(910, rel=0.05)


def test_array_binds_not_dram():
    """The consequence of the memory decision, as an assertion."""
    b = bottleneck(batch=1)
    assert b["binding"] == "array"
    assert b["achievable"] == pytest.approx(b["array_tps"])


def test_dram_was_the_constraint_at_512_gbs():
    """Sanity on the flip: at 512 GB/s the array could have kept up 4x over."""
    assert decode_ceiling(bandwidth_tbs=0.512) == pytest.approx(243, rel=0.05)
    # 910 array tok/s vs 243 DRAM tok/s -> DRAM bound, array 4.3x idle
    assert array_ceiling(batch=1) > 3 * decode_ceiling(bandwidth_tbs=0.512)


def test_more_arrays_barely_helps_at_batch1():
    """GEMV: adding arrays splits N without shortening the K-loop."""
    one = array_ceiling(batch=1, n_arrays=28)
    more = array_ceiling(batch=1, n_arrays=112)
    assert more < 2 * one, (
        "if 4x the arrays gave 4x throughput, the GEMV argument is wrong")


def test_batching_scales_until_dram_binds():
    """The real lever, and where it stops working."""
    b1 = array_ceiling(batch=1)
    b4 = array_ceiling(batch=4)
    assert b4 == pytest.approx(4 * b1, rel=0.05)
    # At batch 4 the array would need ~8.2 TB/s -- exactly the interface.
    assert bottleneck(batch=4)["dram_tps"] < array_ceiling(batch=4) * 1.1


def test_achievable_never_exceeds_either_ceiling():
    for b in (1, 4, 8):
        r = bottleneck(batch=b)
        assert r["achievable"] <= r["dram_tps"] + 1
        assert r["achievable"] <= r["array_tps"] + 1


def test_design_point_summary_is_sane():
    """Die is the compute die; HBM DRAM and package are accounted separately.

    The TDP assertion used to be `< 300`. It failed when the HBM path was added
    and it SHOULD fail: `power_estimate` charges the memory interface at peak
    bandwidth, and 8.2 TB/s at 3.0 pJ/bit is ~429 W of memory power alone.

    That is not a regression, it is the definition surfacing. What a TDP means
    (peak for cooler sizing, or workload-weighted for "what decode costs") is an
    open decision recorded in docs/hbm4-design-point.md §5; until it is made,
    this test pins the peak-charged figure and says so rather than hiding it
    under a threshold that no longer describes anything.
    """
    s = design_point_summary()
    assert 300 < s["die_mm2"] < 450, (
        "die should be the compute die, not LPDDR-PHY-inflated")
    # Peak-bandwidth memory power dominates: 565 W, of which ~429 W is memory.
    assert 500 < s["tdp_w"] < 650, (
        f"TDP {s['tdp_w']:.0f} W does not match peak-bandwidth charging; if the "
        f"power model changed to traffic-weighted, update this and the docs")
    assert s["dram_usd"] > 20000


def test_200_tps_target_still_met():
    """The decision does not threaten the throughput target."""
    assert bottleneck(batch=1)["achievable"] > 200


def test_decode_memory_bandwidth_is_far_below_the_interface():
    """Decode does not stream the interface, and the power difference is 4x.

    `power_estimate` charges cfg.bw_gbs -- the interface peak -- whatever the
    workload. At the design point that is 429 W of memory power, against 200 W
    for 8-bit decode and 100 W for 4-bit. The choice between the two is a
    decision about what a TDP means, so both are reported rather than one being
    baked into a constant.
    """
    w8 = memory_power_by_workload(8)
    w4 = memory_power_by_workload(4)
    assert w8["gbs_used"] < w8["gbs_peak"]
    assert w8["memory_w"] < w8["peak_memory_w"] / 2
    # Precision halves the bytes and therefore the power; it does not change
    # cycles, because the array is MAC-bound at these shapes.
    assert w4["gb_per_token"] == pytest.approx(w8["gb_per_token"] / 2, rel=1e-6)
    assert w4["cycles_per_token"] == pytest.approx(
        w8["cycles_per_token"], rel=1e-6)
    assert w4["memory_w"] == pytest.approx(w8["memory_w"] / 2, rel=1e-6)


def test_design_point_package_fits_one_reticle():
    """4 stacks of 64 GB, not 11 of 24 GB -- and that changes the package class.

    `hbm_at_our_capacity` hardcoded HBM3e's 24 GB/stack and 1.2 TB/s/stack, so
    at 256 GB it reported 11 stacks, 1.95 reticles and a stitched interposer.
    HBM4E is 64 GB/stack at 2.05 TB/s, giving 4 stacks, 805 mm2 and 0.94
    reticles -- under one standard mask.

    Density is the free lever: bandwidth is set by the 2048-bit interface, so
    more GB per stack costs no PHY sites and no footprint.
    """
    from model.competitive import HBM4_TBPS_PER_STACK, hbm_at_our_capacity
    pkg = hbm_at_our_capacity(HBM4E["capacity_gb"], HBM4E["stack_gb"],
                              "HBM4E", HBM4_TBPS_PER_STACK)
    assert pkg["stacks"] == 4
    assert pkg["tb_s"] == pytest.approx(HBM4E["bandwidth_tbs"], rel=0.01)
    assert pkg["reticles"] < 1.0, (
        f"{pkg['reticles']:.2f} reticles means a stitched interposer; the "
        f"design point should fit a standard mask")
    # And the HBM3e constants must give the OTHER answer, or the test above
    # would pass for the wrong reason.
    old = hbm_at_our_capacity(HBM4E["capacity_gb"], 24.0, "HBM3e", 1.2)
    assert old["stacks"] == 11 and old["reticles"] > 1.5


def test_package_cost_shows_which_term_dominates():
    """HBM is ~96% of the BOM; packaging is second and NRE-bound at low volume.

    The package cost is a RANGE with named assumptions, not a quote -- this
    project has no supplier. What it can establish is the shape: the interposer
    itself is a few hundred dollars, while mask and qualification NRE is
    millions and amortises over volume.
    """
    from model.hbm4_design_point import package_cost
    # Positional arguments shifted when `reticles_by_shape` was inserted;
    # name them so a future signature change fails loudly instead.
    low_vol = package_cost(805.0, reticles_by_area=0.94,
                           reticles_by_shape=2.0, volume_units=1_000)
    high_vol = package_cost(805.0, reticles_by_area=0.94,
                            reticles_by_shape=2.0, volume_units=10_000)
    # NRE per unit falls 10x when volume does.
    assert low_vol["nre_per_unit"] == pytest.approx(
        high_vol["nre_per_unit"] * 10, rel=1e-9)
    # The interposer is small money compared with the NRE at these volumes.
    assert high_vol["interposer_usd"] < 1_000
    assert high_vol["nre_usd"] > 1e6
    # And the range must be a range, not a point pretending to be one.
    assert high_vol["per_unit_high_usd"] > high_vol["per_unit_low_usd"]
    assert "no supplier" in high_vol["confidence"]


def test_package_cost_uses_the_shape_not_the_area():
    """A stitched interposer must cost more than a single-mask one.

    The area figure (0.94 reticles) says a single mask would do; the floorplan
    says the layout spans 62 mm and needs stitching. Passing only the area to
    `package_cost` made a stitched part look single-mask and understated it:
    the interposer was $271 rather than $754.
    """
    from model.hbm4_design_point import package_cost
    single = package_cost(805.0, 0.94, 1.0, 10_000)
    stitched = package_cost(805.0, 0.94, 2.0, 10_000)
    assert single["stitched"] is False
    assert stitched["stitched"] is True
    assert stitched["interposer_usd"] > single["interposer_usd"] * 2, (
        "a stitched interposer halves the units per wafer AND loses yield; "
        "it must be far more expensive per unit")
    assert stitched["per_unit_high_usd"] > single["per_unit_high_usd"]


def test_the_design_point_is_stitched_even_though_its_area_fits():
    """The distinction this whole line of work turns on.

    4 stacks of 64 GB occupy 805 mm2 = 0.94 reticles by area, which LOOKS like
    a single standard mask. The layout is 62 mm wide against a 26 x 33 mm
    reticle, so it is stitched. Area answers are not package-class answers.
    """
    import math

    from model.competitive import floorplan_fits_one_reticle
    from model.area_power import ChipConfig, area_estimate
    cfg = ChipConfig(memory="hbm", bw_gbs=8200.0, hbm_stacks=4, dram_gb=256.0)
    die_side = math.sqrt(area_estimate(cfg).die_mm2)
    fp = floorplan_fits_one_reticle(4, 11.0, die_side)
    assert fp["fits_one"] is False
    assert fp["reticles_by_shape"] >= 2.0


def test_the_k_split_is_array_solvable_and_memory_blocked():
    """The design point's central finding, in one assertion.

    R=2 takes the array from 910 to 1,656 tok/s -- 1.8x -- and asks 152% of a
    shipping L2's density to do it. So the split is implementable (it IS
    implemented, in RTL) and unbuildable in int8.

    R=2 on the EXISTING 1-wide port gains nothing at all, because the fill side
    becomes the limit. That was measured in RTL: 130 cycles with starve=31
    against 147 at R=1.
    """
    from model.throughput_target import l2_rate_under_split
    r1 = array_ceiling(1, r_split=1, load_ways=1)
    r2narrow = array_ceiling(1, r_split=2, load_ways=1)
    r2wide = array_ceiling(1, r_split=2, load_ways=2)

    assert r2narrow == pytest.approx(r1, rel=1e-9), (
        "a split wider than the port must not raise the array ceiling")
    assert r2wide > 1.5 * r1, "a fed split should give close to 2x"

    assert l2_rate_under_split(1)["buildable"]
    assert not l2_rate_under_split(2)["buildable"], (
        "R=2 at int8 must be past a shipping L2, or the central finding is "
        "wrong")
