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
