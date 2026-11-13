"""Tests for the HBM-on-SoC option.

Pins what the SoC form factor changes and what it does not -- the second part
is the one that matters, because the instinct is that in-package memory removes
the difficulty, and it does not.
"""

from __future__ import annotations

import pytest

from model.soc_hbm import (
    HBM_GB_PER_STACK, RETICLE_MM2, interposer_layout, package_cost,
    package_yield, soc_memory_options,
)


def test_six_stacks_hold_128gb():
    lay = interposer_layout()
    assert lay[0].stacks == 6
    assert 6 * HBM_GB_PER_STACK >= 128


def test_area_alone_understates_the_packaging_problem():
    """The key correction: width binds, not area.

    One row of six stacks is 1.8 reticles by *area* but 84 mm wide against a
    26 mm reticle. A team reading only the area ratio would badly
    under-estimate what this package requires.
    """
    lay = interposer_layout()
    one_row = lay[0]
    assert one_row.reticles < 2.0, "area ratio looks manageable"
    assert one_row.width_mm > 3 * 26.0, "but it is over three reticles wide"
    assert one_row.exceeds_reticle_width


def test_two_rows_narrows_the_layout_but_does_not_fix_it():
    lay = interposer_layout()
    one, two = lay
    assert two.width_mm < one.width_mm
    assert two.exceeds_reticle_width, (
        "even two rows is wider than a reticle -- this needs stitching")


def test_interposer_area_is_a_few_reticles_at_most():
    """Sanity: not the 6-reticle monster of the 1 TB case."""
    for l in interposer_layout():
        assert l.reticles < 3.0


def test_hbm_dominates_the_bom():
    """This is why the B300 comparison came out level on $/tok/s."""
    pc = package_cost()
    assert pc["hbm_share"] > 0.85
    assert pc["hbm_usd"] > 20 * pc["package_usd"][1]


def test_bom_lands_near_ten_thousand():
    pc = package_cost()
    assert 8_000 < pc["total_lo"] < 12_000


def test_package_yield_falls_with_stack_yield():
    """Six stacks multiply: a weak supplier hurts more than linearly."""
    good = package_yield(hbm_stack_yield=0.995)["package_yield"]
    bad = package_yield(hbm_stack_yield=0.90)["package_yield"]
    assert good > bad
    assert bad < 0.5, "90% per stack should cost over half the good packages"


def test_package_yield_is_die_yield_times_stack_product():
    y = package_yield(die_yield=0.728, hbm_stack_yield=0.98, stacks=6)
    assert y["package_yield"] == pytest.approx(0.728 * 0.98 ** 6)


def test_both_options_are_socs():
    """The customer-facing difference is zero; both are one package."""
    opts = soc_memory_options()
    assert len(opts) == 2
    assert all("package" in o for o in opts)


def test_hbm_option_is_dramatically_faster():
    opts = {o["memory"].split()[0]: o for o in soc_memory_options()}
    hbm = next(v for k, v in opts.items() if "HBM" in k)
    lp = next(v for k, v in opts.items() if "LPDDR" in k)
    assert hbm["tok_s"] > 10 * lp["tok_s"]


def test_supply_is_the_differentiator_not_speed():
    """The whole point: HBM's obstacle is procurement, not engineering."""
    ls = {o["memory"].split()[0]: o for o in soc_memory_options()}
    hbm = next(v for k, v in ls.items() if "HBM" in k)
    lp = next(v for k, v in ls.items() if "LPDDR" in k)
    assert "sold out" in hbm["supply"] or "allocation" in hbm["supply"]
    assert "commodity" in lp["supply"]
