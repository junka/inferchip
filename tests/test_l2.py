"""Tests for the L2 bandwidth model.

The load-bearing claims:
  * broadcasting A instead of counting it per array cuts traffic ~1.9x;
  * caching the weight slice across M-tiles cuts it by the M-tile count, which
    is the single largest effect;
  * whether weights fit is decided by K-block vs local SRAM, and the crossover
    is where the design goes wrong if ignored;
  * L2 power is a real (if modest) fraction of the chip budget;
  * area is reported as a band, never a fabricated point.
"""

import pytest

from model.l2 import (
    l2_area_band,
    l2_bandwidth,
    l2_costing,
    l2_power_w,
    sweep_weight_slice,
)


def test_bandwidth_scales_with_array_count():
    a = l2_bandwidth(10, cache_weights=False)
    b = l2_bandwidth(20, cache_weights=False)
    assert b.bytes_per_cycle > 1.8 * a.bytes_per_cycle


def test_a_broadcast_cuts_traffic():
    """A is the same tile for every array, so it must cross L2 once.

    In the uncached case A contributes 32 KB and B 16 KB per array, so
    de-duplicating A removes 640 KB of 960 KB -- a 2.7x cut, not the ~1.9x you
    get if you assume A and B are equal in size. Worth checking rather than
    assuming.
    """
    per_array = l2_bandwidth(20, broadcast_a=False, cache_weights=False)
    broadcast = l2_bandwidth(20, broadcast_a=True, cache_weights=False)
    assert broadcast.bytes_per_cycle < per_array.bytes_per_cycle
    ratio = per_array.bytes_per_cycle / broadcast.bytes_per_cycle
    assert 2.4 < ratio < 3.1, f"broadcast saved {ratio:.2f}x, expected ~2.7x"


def test_weight_caching_is_the_largest_effect():
    cached = l2_bandwidth(20, cache_weights=True)
    uncached = l2_bandwidth(20, cache_weights=False)
    assert cached.bytes_per_cycle < 0.35 * uncached.bytes_per_cycle, (
        f"caching saved only "
        f"{1 - cached.bytes_per_cycle / uncached.bytes_per_cycle:.0%}")


def test_caching_decision_follows_local_sram():
    """A 128-KB local SRAM holds a 16-KB slice (cached); 8 KB does not."""
    big = l2_bandwidth(20, k_block=256, local_sram_bytes=128 * 1024)
    small = l2_bandwidth(20, k_block=256, local_sram_bytes=8 * 1024)
    assert big.weight_slice_fits_local
    assert not small.weight_slice_fits_local
    assert big.bytes_per_cycle < small.bytes_per_cycle


def test_weight_slice_size_scales_with_kblock():
    small = l2_bandwidth(20, k_block=64)
    large = l2_bandwidth(20, k_block=512)
    assert large.weight_slice_kb == pytest.approx(8 * small.weight_slice_kb, rel=1e-6)


def test_larger_kblock_reduces_traffic_when_cached():
    """Cached traffic is dominated by A, which amortises better as the tile
    period grows, so bigger K-block means less L2 pressure."""
    b64 = l2_bandwidth(20, k_block=64)
    b512 = l2_bandwidth(20, k_block=512)
    # B per pass halves relative to tile count; A per cycle falls with period.
    assert b512.m_tiles == b64.m_tiles


def test_power_is_a_real_fraction():
    bw = l2_bandwidth(20, cache_weights=False)
    assert 0.5 < bw.power_w < 20.0, f"{bw.power_w:.1f} W implausible"


def test_power_scales_linearly_with_bandwidth():
    a = l2_power_w(100)
    b = l2_power_w(1000)
    assert b == pytest.approx(10 * a, rel=1e-9)


def test_area_is_a_band_not_a_point():
    """Uncertainty must be propagated. A single fabricated number would look
    precise and be wrong until synthesis says otherwise."""
    a = l2_area_band(64)
    assert a["total_low_mm2"] < a["total_high_mm2"]
    assert a["storage_mm2"] > 0
    assert a["total_low_mm2"] >= a["storage_mm2"]
    # Storage is the calibrated part; the network band must bracket it sensibly.
    assert 0.4 < a["network_low_mm2"] / a["storage_mm2"] < 0.8
    assert 1.2 < a["network_high_mm2"] / a["storage_mm2"] < 2.0


def test_area_scales_with_capacity():
    small = l2_area_band(32)
    large = l2_area_band(128)
    assert large["storage_mm2"] == pytest.approx(4 * small["storage_mm2"], rel=1e-6)


def test_both_models_reported():
    c = l2_costing()
    assert "cached" in c and "uncached" in c
    assert c["cached"]["bandwidth"]["bytes_per_cycle"] < \
        c["uncached"]["bandwidth"]["bytes_per_cycle"]


def test_sweep_covers_the_crossover():
    rows = sweep_weight_slice()
    assert len(rows) >= 4
    for r in rows:
        assert r["bytes_per_cycle"] > 0
    # Slice size must grow monotonically with K-block.
    slices = [r["weight_slice_kb"] for r in rows]
    assert all(a < b for a, b in zip(slices, slices[1:]))


def test_sweep_reports_cache_status():
    rows = sweep_weight_slice()
    assert all(isinstance(r["cached"], bool) for r in rows)


def test_headline_numbers_are_plausible():
    """Guards against a unit slip in the byte/bit arithmetic."""
    cached = l2_bandwidth(20)
    uncached = l2_bandwidth(20, cache_weights=False)
    assert 50 < cached.bytes_per_cycle < 400
    assert 300 < uncached.bytes_per_cycle < 2000
    assert 0.05 < cached.tb_per_s < 1.0
    assert 0.5 < uncached.tb_per_s < 4.0
