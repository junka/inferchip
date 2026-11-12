"""Tests for the SRAM audit.

The point of these is not to pin numbers, it is to pin the *relationships*
that the audit claims and that the design depends on:

  * capacity is not binding
  * the per-bank shape is forced by skew, and is far below efficient macro size
  * bandwidth demand dominates, and grows with activation precision
  * the model's area factor is optimistic for small banks
"""

from __future__ import annotations

import pytest

from model.sram_audit import (
    DEFAULT_K_BLOCK, DEFAULT_N_BUF, DEFAULT_SIDE, area_three_ways,
    audit, bandwidth_demand, local_sram_shape,
)


def test_bank_count_is_forced_by_skew():
    """2 * S * N_BUF banks per array: one address per (bank, operand)."""
    s = local_sram_shape(n_arrays=1, side=8, k_block=16, n_buf=3)
    assert s.n_banks_per_array == 8 * 3 * 2
    assert s.bits_per_bank == 16 * 8


def test_one_buffer_matches_the_rtl_allocation():
    """tile_sram allocates S banks of K_BLOCK bytes per buffer."""
    s = local_sram_shape(n_arrays=1, side=128, k_block=256, n_buf=3)
    # 128 banks * 256 bytes = 32 KB per buffer; 3 buffers * 2 operands = 192 KB
    assert s.bits_per_array / 8 / 1024 == pytest.approx(192.0)


def test_local_buffers_stay_far_below_l2():
    """Local SRAM is a rounding error next to L2, so capacity cannot bind."""
    a = audit()
    assert a["shape"]["total_mb"] < a["l2_mb"] / 5


def test_banks_are_below_efficient_macro_size():
    """A 2 Kbit bank is what forces periphery-dominated area.

    This is the whole area-uncertainty story: if K_BLOCK were large enough the
    bank would reach efficient macro size and the 1.6x factor would be fine.
    """
    small = local_sram_shape(n_arrays=1, side=128, k_block=256, n_buf=3)
    big = local_sram_shape(n_arrays=1, side=128, k_block=8192, n_buf=3)
    assert small.bits_per_bank < 16 * 1024        # under the 16 Kbit floor
    assert big.bits_per_bank >= 16 * 1024


def test_area_spread_reflects_macro_shape():
    """Small-macro area must exceed the L2-shaped estimate, and not by a bit."""
    rows = area_three_ways(local_sram_shape())
    assert rows[0]["mm2"] < rows[1]["mm2"] < rows[2]["mm2"]
    assert rows[1]["mm2"] / rows[0]["mm2"] > 2.0


def test_flip_flop_area_is_the_todays_hardware():
    """Yosys infers no memory, so today's RTL costs one DFF per bit."""
    rows = area_three_ways(local_sram_shape())
    assert rows[-1]["mm2"] > 20.0, (
        "if this ever drops, memory inference started working and the audit "
        "should be re-run")


def test_bandwidth_grows_with_activation_precision():
    """fp16 activations move 1.5x the bytes of int8 at the same weight width.

    16 B/step (8+8) versus 24 B/step (16+8) -- a 1.5x, not a 2x. Writing "2x"
    here is the easy mistake: only the activation term doubles.
    """
    rows = bandwidth_demand(precisions=((8, 8, "int8"), (16, 8, "fp16")))
    assert rows[1]["bytes_per_cycle"] == pytest.approx(
        rows[0]["bytes_per_cycle"] * 3 / 2)


def test_bandwidth_is_the_binding_resource():
    """Aggregate local read rate should exceed a flagship GPU's whole L2."""
    rows = bandwidth_demand()
    assert rows[0]["tb_per_s"] > 10.0, "int8 aggregate below 10 TB/s?"
    assert rows[1]["tb_per_s"] > rows[0]["tb_per_s"]


def test_sram_energy_margin_is_thin_at_int8():
    """int8 fits the model's allowance; that is the precision the spec uses."""
    from model.area_power import ChipConfig, area_estimate, power_estimate
    cfg = ChipConfig()
    p = power_estimate(cfg, cfg.util_sustained, area_estimate(cfg).die_mm2)
    int8 = bandwidth_demand()[0]
    assert int8["power_low_w"] < p.sram_w < int8["power_high_w"], (
        "int8 should straddle the allowance: comfortable at the optimistic "
        "energy, over at the pessimistic one")


def test_fp16_activations_exceed_the_flat_allowance():
    """This is a modelling gap, asserted so it cannot be quietly forgotten.

    `area_power` charges SRAM as a flat 15% of compute energy. That ignores
    both how many bytes move and how wide they are. At fp16 activations the
    pessimistic local-SRAM energy (0.08 pJ/bit, reads+writes) exceeds the
    allowance by ~2x.

    The right fix is to derive SRAM energy from bytes moved rather than from
    compute energy, but that requires an energy model for the memory compiler
    that does not exist here. Until then this test records the hole.
    """
    from model.area_power import ChipConfig, area_estimate, power_estimate
    cfg = ChipConfig()
    p = power_estimate(cfg, cfg.util_sustained, area_estimate(cfg).die_mm2)
    fp16 = next(r for r in bandwidth_demand() if "fp16 act / int8" in r["label"])
    assert fp16["power_high_w"] > p.sram_w, (
        "if this stops failing, area_power's SRAM rule was fixed -- update "
        "this test rather than deleting it")


def test_audit_area_fits_the_fabric_overhead_budget():
    """Even the pessimistic macro column must fit the 1.6x fabric overhead."""
    a = audit()
    assert a["local_area"][1]["mm2"] < a["overhead_budget_mm2"]


def test_defaults_match_the_model():
    """The audit must describe the same machine the rest of the model does."""
    assert DEFAULT_SIDE == 128
    assert DEFAULT_K_BLOCK == 256
    assert DEFAULT_N_BUF == 3
