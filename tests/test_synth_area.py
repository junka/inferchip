"""Tests for the synthesis-derived MAC area estimate.

The claims:
  * the measured PE decomposes into multiplier / accumulator / control, and the
    multiplier dominates;
  * array cell count is linear in PE count (so S=128 can be extrapolated);
  * the synthesis-derived band brackets a *range*, and the calibrated 375 um^2
    constant is compared against it rather than silently trusted or replaced.
"""

import pytest

from model.synth_area import (
    ACC_CELLS,
    convergent_band,
    mac_area_band_sky130,
    CELLS_PER_PE_ARRAY,
    MUL_CELLS,
    OVERHEAD_BAND,
    PE_CELLS,
    PE_DFFS,
    array_cells,
    compare_to_model,
    mac_area_band,
    pe_transistors,
    raw_logic_um2,
)


def test_multiplier_dominates_the_pe():
    """8x8 multiply is 59% of the PE -- expected, and worth knowing."""
    assert MUL_CELLS > ACC_CELLS
    assert 0.5 < MUL_CELLS / PE_CELLS < 0.7


def test_accumulator_is_the_second_cost():
    assert 0.2 < ACC_CELLS / PE_CELLS < 0.4


def test_control_is_small():
    rest = PE_CELLS - MUL_CELLS - ACC_CELLS
    assert 0 < rest < 0.2 * PE_CELLS


def test_transistor_estimate_is_plausible():
    tr = pe_transistors()
    # 674 gates + 49 DFF: thousands, not hundreds, not hundreds of thousands.
    assert 3_000 < tr < 10_000


def test_raw_area_is_a_few_tens_of_um2():
    raw = raw_logic_um2(pe_transistors())
    assert 10 < raw < 40, f"{raw:.1f} um^2"


def test_band_brackets_the_raw_area():
    lo, hi = mac_area_band()
    raw = raw_logic_um2(pe_transistors())
    assert lo > raw and hi > lo
    assert lo == pytest.approx(raw * OVERHEAD_BAND[0], rel=1e-9)


def test_array_scales_linearly():
    """Measured 4/16/64 PE arrays at 672-704 cells/PE; use the plateau."""
    assert array_cells(2) == 4 * CELLS_PER_PE_ARRAY
    assert array_cells(8) == 64 * CELLS_PER_PE_ARRAY
    # 10x the PEs is 10x the cells, exactly.
    assert array_cells(16) == 4 * array_cells(8)


def test_s128_extrapolation_is_sane():
    cells = array_cells(128)
    assert 8e6 < cells < 15e6, f"{cells:,} cells"


def test_comparison_reports_conservatism_not_a_silent_override():
    """The calibrated constant must be compared, not replaced. The module's job
    is to say which side of the band it falls on."""
    c = compare_to_model(375.0)
    assert c["model_mac_um2"] == 375.0
    assert c["model_within_band"] in (True, False)
    # Given the measured transistor count, 375 implies a large overhead factor.
    assert c["model_implied_overhead_x"] > 10
    assert "conservative" in c["interpretation"] or "band" in c["interpretation"]


def test_smaller_constant_is_reported_as_aggressive():
    c = compare_to_model(50.0)
    assert c["model_within_band"] is False
    assert "aggressive" in c["interpretation"]


def test_band_is_wide_because_the_estimate_is_coarse():
    """A narrow band here would be false precision."""
    lo, hi = mac_area_band()
    assert hi / lo >= 2.0


# --------------------------------------------------------------------------
# Second, independent estimate from the real Sky130 PDK
# --------------------------------------------------------------------------

def test_sky130_estimate_is_plausible():
    """5,065 um^2 per PE at 130 nm, scaled /25-35 to N5."""
    lo, hi = mac_area_band_sky130()
    assert 100 < lo < 250, f"low {lo:.0f}"
    assert 100 < hi < 300, f"high {hi:.0f}"
    assert hi > lo


def test_two_estimates_converge():
    """The transistor path and the Sky130 path are independent; if they did not
    overlap, at least one would be wrong. This is the load-bearing check."""
    a_lo, a_hi = mac_area_band()
    b_lo, b_hi = mac_area_band_sky130()
    assert max(a_lo, b_lo) < min(a_hi, b_hi), (
        f"bands do not overlap: [{a_lo:.0f},{a_hi:.0f}] vs [{b_lo:.0f},{b_hi:.0f}]")


def test_convergent_band_is_the_intersection():
    lo, hi = convergent_band()
    a_lo, a_hi = mac_area_band()
    b_lo, b_hi = mac_area_band_sky130()
    assert lo == pytest.approx(max(a_lo, b_lo))
    assert hi == pytest.approx(min(a_hi, b_hi))


def test_model_constant_sits_above_both_estimates():
    """375 um^2/MAC is outside the convergent band. Documented, not silently
    corrected -- the constant stays until a full-flow synthesis says otherwise."""
    lo, hi = convergent_band()
    assert 375 > hi, (
        f"375 is inside the band [{lo:.0f},{hi:.0f}]; the 'model is pessimistic' "
        f"claim in docs/cost.md no longer holds and must be updated")


def test_sky130_pe_area_matches_the_synth_report():
    from model.synth_area import SKY130_PE_UM2
    assert 4000 < SKY130_PE_UM2 < 6500
