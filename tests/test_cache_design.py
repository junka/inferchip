"""Tests for the two-level memory design analysis.

The claims being pinned:

  * neither level is a cache, and they do different jobs
  * capacity is not what covers latency (the BDP is tiny)
  * chunk time, not capacity, decides whether buffering is deep enough
"""

from __future__ import annotations

import pytest

from model.cache_design import (
    DEFAULT_DRAM_NS, DEFAULT_L2_NS, bandwidth_delay_product, latency_budget,
    level_roles, operand_reuse, per_chunk_timing,
)


def test_bdp_is_bytes_not_capacity():
    """25 KB keeps 256 GB/s busy -- 64 MB of L2 is not for covering delay."""
    bdp = bandwidth_delay_product(256e9, 100)
    assert bdp == pytest.approx(25_600, rel=0.01)
    assert bdp < 100 * 1024


def test_bdp_scales_linearly_with_latency_and_rate():
    assert bandwidth_delay_product(256e9, 200) == pytest.approx(
        2 * bandwidth_delay_product(256e9, 100))
    assert bandwidth_delay_product(512e9, 100) == pytest.approx(
        2 * bandwidth_delay_product(256e9, 100))


def test_both_levels_are_scratchpads():
    """If either ever becomes a cache, the cycle model stops being static."""
    for row in level_roles():
        assert row["kind"] == "scratchpad", (
            f"{row['level']} is a cache; the static schedule assumption "
            f"no longer holds")


def test_levels_have_different_roles():
    """L1 is for bandwidth, L2 for latency hiding -- that is the design."""
    roles = {r["level"]: r["role"] for r in level_roles()}
    assert "BANDWIDTH" in roles["L1 local SRAM"]
    assert "LATENCY" in roles["L2 shared SRAM"]


def test_capacity_exceeds_bandwidth_delay_product_but_narrower_than_it_was():
    """Both levels still cover their in-flight need -- by 82x and 14x.

    The assertion used to be `> 50x` for both, which held at the LPDDR5X
    defaults (256 GB/s and 0.2 TB/s) where the ratios were 2621x and 197x. At
    the 8.2 TB/s design point the L2->local hop drops to **14x**: the local
    buffer is 576 KB against 42 KB in flight at 15 ns.

    That is the honest number and it is worth keeping in view. The conclusion --
    capacity is not what covers latency -- survives, but the L2 path has gone
    from comfortable to merely sufficient, and a slower local SRAM or a deeper
    L2 hop would eat the remaining margin.
    """
    rows = {b.name: b for b in latency_budget()}
    assert rows["DRAM -> L2"].coverage_ratio > 50
    assert rows["L2 -> local"].coverage_ratio > 10, (
        f"L2->local: only {rows['L2 -> local'].coverage_ratio:.0f}x coverage; "
        f"the local buffer is becoming the constraint")
    # And the DRAM hop must still dwarf the L2 hop -- if they invert, the
    # argument about which level does what has changed.
    assert (rows["DRAM -> L2"].coverage_ratio
            > rows["L2 -> local"].coverage_ratio)


def test_l1_capacity_matches_the_rtl():
    """192 KB per array is what tile_sram's parameters imply, not a guess."""
    local = next(b for b in latency_budget() if "local" in b.name)
    # 192 KB * N_BUF effectively held per array, but compare to one buffer set
    assert local.covered_by_bytes >= 192 * 1024


def test_chunk_time_is_the_right_metric():
    """Per-chunk time, not capacity, decides if N_BUF refills are enough."""
    t = per_chunk_timing()
    assert t["chunks"] > 0
    assert t["dram_ns_per_chunk"] > 0
    assert t["compute_ns_per_chunk"] > 0


def test_chunk_timing_reports_which_side_binds():
    """Whichever side binds, the module must say so rather than assume one.

    This test used to assert `dram_bound` outright -- true when the model ran
    at 256 GB/s. At the 8.2 TB/s design point the chunk is compute-bound, which
    is exactly the case the old assertion said would mean "this analysis should
    be revisited". It was revisited: the answer is compute.

    So the assertion is now that the verdict is present and self-consistent,
    and the latency analysis below is only meaningful while DRAM binds -- which
    `test_three_buffers_cover_lpddr5x_latency` is guarded on.
    """
    t = per_chunk_timing()
    assert isinstance(t["dram_bound"], bool)
    # The bound must follow from the two times, not be asserted independently.
    assert t["dram_bound"] == (t["dram_ns_per_chunk"] > t["compute_ns_per_chunk"])


def test_three_buffers_cover_lpddr5x_latency():
    """N_BUF=3 permits two refills in flight; that covers ~300 ns.

    Only meaningful while DRAM binds: if compute is the chunk, refill depth is
    not what hides latency and the comparison says nothing. Guarded rather
    than deleted, because the LPDDR5X configuration this was written against
    is still a valid one to check if the design ever moves back.
    """
    t = per_chunk_timing()
    if not t["dram_bound"]:
        return
    budget_ns = 2 * t["dram_ns_per_chunk"]
    assert budget_ns > 250, (
        f"two refills only cover {budget_ns:.0f} ns; loaded LPDDR5X can "
        f"exceed that")


def test_default_latencies_are_not_optimistic():
    """Using the unloaded DRAM figure is how memory systems get designed wrong."""
    assert DEFAULT_DRAM_NS >= 80, "default DRAM latency looks unloaded"
    assert DEFAULT_L2_NS <= 30, "on-die L2 hop should be tens of ns at most"


# ---------------------------------------------------------------------------
# Request shape: fused versus split
# ---------------------------------------------------------------------------

def test_fused_request_is_bounded_by_the_product_of_individual_rates():
    """A fused A+B request cannot beat P(A hit) * P(B hit).

    This is the finding that decides what L2 work comes first: no amount of
    storage lifts a product, so the interface has to change before a bigger
    scratchpad pays for itself.
    """
    rows = [r for r in operand_reuse() if r.capacity >= 4096 and r.n_m_tiles > 1]
    assert rows, "need at least one shape with reuse and adequate capacity"
    for r in rows:
        assert r.fused_hit_rate == pytest.approx(r.product_bound, abs=1e-9), (
            f"{r.shape}: fused {r.fused_hit_rate:.3f} != "
            f"A*B {r.product_bound:.3f}")


def test_splitting_the_streams_beats_the_fused_request():
    """Independent operand streams serve strictly more requests."""
    for r in operand_reuse():
        assert r.split_saved >= r.fused_hit_rate, (
            f"{r.shape}: split {r.split_saved:.3f} should not lose to fused "
            f"{r.fused_hit_rate:.3f}")


def test_below_the_working_set_the_fused_rate_collapses_to_zero():
    """Not 'somewhere in between' -- the product needs both live sets at once."""
    small = [r for r in operand_reuse() if r.capacity == 16]
    assert small, "expected the undersized-capacity rows"
    for r in small:
        assert r.fused_hit_rate == 0.0, (
            f"{r.shape} at capacity {r.capacity}: fused rate "
            f"{r.fused_hit_rate} should be zero")


def test_batch_one_has_nothing_to_cache():
    """Decode at batch 1 is one m-tile, so operand reuse is near zero.

    Consistent with docs/tile-seq.md: the walk order only matters once
    m_tiles > 1.
    """
    b1 = [r for r in operand_reuse() if r.n_m_tiles == 1]
    assert b1
    for r in b1:
        assert r.split_b_hit_rate == 0.0
        assert r.split_saved <= 0.25 + 1e-9


def test_prefetch_window_is_the_array_consuming_a_kblock():
    """The window a refill must land in is set by the ARRAY, not by DRAM.

    This test pins a mistake that stood for a long time: the sensitivity table
    compared DRAM latency against `dram_cycles/chunks` -- the layer's DRAM time
    averaged over every chunk, 6 ns -- and concluded that 60 ns of latency
    would need 11 buffers.

    That is a throughput figure. The window a prefetched k-block has to arrive
    inside is however long the array spends consuming the previous one, which
    is `k_block` cycles. At S=128/k_block=256/1.5 GHz that is 171 ns, and
    N_BUF=3 gives two of them -- 341 ns of slack, which covers every latency
    this project has considered.
    """
    t = per_chunk_timing()
    assert t["kblock_ns"] == pytest.approx(256 / 1.5, rel=1e-9)
    assert t["prefetch_ns_2buf"] == pytest.approx(2 * t["kblock_ns"])
    # The window must be far larger than the average DRAM chunk time; if these
    # ever converge, one of them has stopped meaning what it says.
    assert t["prefetch_ns_2buf"] > 10 * t["dram_ns_per_chunk"]


def test_realistic_dram_latencies_are_hidden_at_n_buf_three():
    """300 ns is covered; the old table said it needed 51 buffers."""
    t = per_chunk_timing()
    assert 300 < t["prefetch_ns_2buf"], (
        f"300 ns latency should fit the {t['prefetch_ns_2buf']:.0f} ns window")
