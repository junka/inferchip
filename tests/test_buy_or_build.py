"""Tests for the buy-or-build boundary.

The claim to pin: HBM is always purchased, the project tapes out exactly one
die, and the HBM PHY is a licensing dependency it cannot engineer around.
"""

from __future__ import annotations

import pytest

from model.buy_or_build import (
    PACKAGE_DIES, custom_base_die, licensing_reality, phy_area,
)


def test_exactly_one_die_is_ours():
    """Four dies in the package; only the compute die is the project's."""
    owners = [d.owner for d in PACKAGE_DIES]
    assert owners.count("you") == 1
    assert PACKAGE_DIES[0].name == "compute die"


def test_dram_dies_belong_to_the_vendor():
    """Nobody in this project designs DRAM. Not a preference -- a fact."""
    dram = next(d for d in PACKAGE_DIES if "DRAM dies" in d.name)
    assert dram.owner == "DRAM vendor"
    assert "nobody designs" in dram.role.lower()


def test_base_die_is_the_vendors_even_though_it_is_logic():
    """HBM4 moved the base die to a logic process; it is still theirs."""
    base = next(d for d in PACKAGE_DIES if "base die" in d.name)
    assert base.owner == "DRAM vendor"
    assert "logic" in base.process


def test_interposer_is_a_service_not_a_purchase_of_ip():
    inter = next(d for d in PACKAGE_DIES if d.name == "interposer")
    assert "foundry" in inter.owner or "OSAT" in inter.owner


def test_phy_area_is_small():
    """PHY area is ~2% of the die. The obstacle is analogue engineering."""
    p = phy_area(4, "N5")
    assert p["pct_of_die"] < 5.0
    assert p["total_mm2"] < 10.0


def test_phy_area_grows_with_stack_count():
    assert phy_area(8)["total_mm2"] == pytest.approx(2 * phy_area(4)["total_mm2"])


def test_phy_is_flagged_as_the_hard_dependency():
    rows = {r["item"]: r for r in licensing_reality()}
    assert "hard dependency" in rows["HBM4 PHY"]["note"]


def test_controller_is_writable_but_phy_is_not():
    """Digital logic is this team's competence; analogue is not."""
    rows = {r["item"]: r for r in licensing_reality()}
    assert "writable" in rows["HBM4 controller"]["note"]
    assert "analogue" in rows["HBM4 PHY"]["note"]


def test_hbm_stacks_have_no_build_option():
    rows = {r["item"]: r for r in licensing_reality()}
    assert "always purchased" in rows["HBM stacks"]["note"]


def test_custom_base_die_is_not_commercially_available_to_us():
    """Technically possible, gated on hyperscaler volume."""
    c = custom_base_die()
    assert c["technically_possible"]
    assert "not available" in c["verdict"]
    assert "hyperscaler" in c["who_gets_it"]


def test_custom_base_die_would_not_be_worth_it_for_us():
    """The compute die already does that job, better, at N5."""
    c = custom_base_die()
    assert "already exists" in c["what_it_would_buy"]
