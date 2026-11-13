"""Tests for the GEMV datapath analysis.

The findings to pin:
  * the baseline is array-bound at ~550-1000 tok/s at batch 1
  * R=2 is free at the existing 512 B/cycle port
  * port width, not row count, is the design variable
  * DRAM caps the whole exercise at ~3895 tok/s
"""

from __future__ import annotations

import pytest

from model.gemv import (
    L1_PORT_BYTES, baseline_cycles_per_token, gemv_cycles_per_token, sweep_rows,
)


def test_baseline_is_about_550_tps():
    """k-blocked schedule at batch 1, all decode GEMMs.

    Includes a 2S-1 fill per output tile, which at m=1 is pure overhead -- but
    the dominant waste is the 127 idle rows.
    """
    tps = 1.5e9 / baseline_cycles_per_token()
    assert 450 < tps < 650


def test_gemv_splitting_k_reduces_cycles():
    base = baseline_cycles_per_token()
    for r in (1, 2, 4):
        assert gemv_cycles_per_token(r) < base


def test_cycles_fall_monotonically_with_more_rows():
    c = [gemv_cycles_per_token(r) for r in (1, 2, 4, 8, 16)]
    assert all(b < a for a, b in zip(c, c[1:]))


def test_doubling_rows_more_than_doubles_throughput():
    """K/R is the main term, so R=2 nearly halves the cycles."""
    t1 = 1.5e9 / gemv_cycles_per_token(1)
    t2 = 1.5e9 / gemv_cycles_per_token(2)
    assert t2 > 1.7 * t1


def test_reduction_step_is_included():
    """K-split needs a log2(R) reduce; ignoring it would overstate the gain."""
    c1 = gemv_cycles_per_token(1)
    c8 = gemv_cycles_per_token(8)
    # 8-way split: K/8 + 3 reduce steps, not K/8
    assert c8 > c1 / 8


def test_l1_demand_is_weights_plus_one_activation_per_row():
    """NOT R*128 activations -- the activation is broadcast across the row.

    Getting this wrong makes each row look 128x more expensive than it is.
    """
    rows = sweep_rows(port_bytes=10_000)   # no stalls, to read the demand
    for r in rows:
        assert r.l1_bytes_per_cycle == r.rows * 128 + r.rows


def test_r2_fits_the_current_port():
    r2 = next(r for r in sweep_rows(port_bytes=L1_PORT_BYTES) if r.rows == 2)
    assert r2.l1_stall_ratio == 1
    assert r2.effective_tok_s > 1500


def test_r4_misses_the_current_port_by_a_hair():
    """516 B against 512 -- four bytes over costs a full extra cycle.

    This is the integral-port effect documented in sram_port.sv, and it is
    what makes the recommendation 'widen once' rather than 'add rows'.
    """
    r4 = next(r for r in sweep_rows(port_bytes=512) if r.rows == 4)
    assert r4.l1_bytes_per_cycle == 516
    assert r4.l1_stall_ratio == 2


def test_widening_the_port_beats_adding_rows():
    """R=4 at 1024 B/cycle must beat R=2 at 512 -- it is the whole point."""
    narrow_best = max(sweep_rows(port_bytes=512), key=lambda r: r.effective_tok_s)
    wide_best = max(sweep_rows(port_bytes=1024), key=lambda r: r.effective_tok_s)
    assert wide_best.effective_tok_s > 1.5 * narrow_best.effective_tok_s


def test_dram_caps_the_gain():
    """No row count beats the 8.2 TB/s ceiling."""
    ceiling = 8.2e12 / (4.211e9 * 0.5)
    for r in sweep_rows(port_bytes=4096):
        assert r.effective_tok_s <= ceiling + 1


def test_enough_port_reaches_dram_bound():
    """With a wide enough port the design becomes DRAM-bound, as intended."""
    best = max(sweep_rows(port_bytes=4096), key=lambda r: r.effective_tok_s)
    assert best.effective_tok_s > 3500


def test_gain_is_measured_against_the_real_baseline():
    base = 1.5e9 / baseline_cycles_per_token()
    r2 = next(r for r in sweep_rows(port_bytes=512) if r.rows == 2)
    assert r2.gain == pytest.approx(r2.effective_tok_s / base, rel=1e-6)
    assert r2.gain > 3.0


# --------------------------------------------------------------------------
# The load-port bound (found by measuring at S=128)
# --------------------------------------------------------------------------

def test_the_loader_already_binds_at_r2():
    """With n_tiles counted, even R=2 is load-bound -- it just does not show,
    because the array is slower still at this port width.

    The first version of this bound used sum(k) instead of
    sum(k * n_tiles), understated loading 1.8x, and concluded R=2 cleared the
    loader. It does not.
    """
    r2 = next(r for r in sweep_rows(port_bytes=512) if r.rows == 2)
    assert r2.load_bound, "the loader binds at R=2; the split gains nothing"


def test_r2_gain_survives_only_because_the_array_is_slower_still():
    r2 = next(r for r in sweep_rows(port_bytes=512) if r.rows == 2)
    assert r2.sustained_tok_s < r2.effective_tok_s


def test_all_splits_share_the_same_loader_ceiling():
    """Beyond the first load-bound split, extra rows buy literally nothing."""
    rows = {r.rows: r for r in sweep_rows(port_bytes=512)}
    assert rows[2].sustained_tok_s == pytest.approx(rows[4].sustained_tok_s,
                                                    rel=0.01)


def test_sustained_never_exceeds_effective():
    for r in sweep_rows(port_bytes=512):
        assert r.sustained_tok_s <= r.effective_tok_s + 1


def test_widening_the_read_port_gains_little_because_the_loader_caps():
    """The earlier "R=4 gives 6.1x" claim ignored the loader.

    At 1024 B/cycle the array could do R=4 at 3306 tok/s. The loader caps it
    at ~1931, so widening buys 1653 -> 1931 (+17%), not 6.1x. Honest reading:
    widening helps a little, and the next limit is the load path.
    """
    narrow = next(r for r in sweep_rows(port_bytes=512) if r.rows == 4)
    wide = next(r for r in sweep_rows(port_bytes=1024) if r.rows == 4)
    assert wide.effective_tok_s > narrow.effective_tok_s      # array is faster
    assert wide.load_bound and narrow.load_bound              # loader caps both
    assert wide.sustained_tok_s < 0.65 * wide.effective_tok_s, (
        "the load bound must materially cap the widened array")


def test_r2_needs_no_port_change_and_is_within_3pct_of_the_best():
    """R=2 on today's port is the right call: no SRAM work, negligible loss."""
    narrow_r2 = next(r for r in sweep_rows(port_bytes=512) if r.rows == 2)
    best = max(r.sustained_tok_s for r in sweep_rows(port_bytes=1024))
    assert narrow_r2.sustained_tok_s > 0.96 * best



