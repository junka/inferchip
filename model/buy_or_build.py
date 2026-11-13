"""Buy or build: what in an HBM package is yours, and what you must purchase.

The question "do I purchase HBM or build it into the logic die" contains a
category error, and it is the most expensive one available to this project.
There are four dies in the package and you own exactly one:

  compute die     YOURS. The only die you tape out.
  HBM DRAM dies   DRAM vendor's. Nobody designs their own DRAM.
  HBM base die    DRAM vendor's, but now a LOGIC process under HBM4.
  interposer      foundry/OSAT (CoWoS-class). You design the floorplan.

So HBM is *always* purchased. There is no version of this where the project
fabrics DRAM, and no version where the DRAM vendor builds your compute logic.
The real questions are narrower:

  1. Do we licence an HBM PHY, or build one?  -> licence. Not close.
  2. Do we ask the DRAM vendor for a custom base die?  -> hyperscaler play.
  3. Do we design the interposer, or buy a reference one?  -> design the
     floorplan, they build it.

This module prices each of those and states the one hard constraint: an HBM
PHY is analogue, multi-year, and site-licensed. A "no purchased IP" project
cannot do HBM *or* LPDDR5X without making an exception there -- which the spec
already records, and which this module makes explicit.

Run:  python3 -m model.buy_or_build
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig, area_estimate

__all__ = [
    "Die",
    "PACKAGE_DIES",
    "phy_area",
    "licensing_reality",
    "custom_base_die",
    "GB",
]

GB = 1e9


@dataclass
class Die:
    name: str
    owner: str
    process: str
    role: str

    def as_dict(self) -> Dict[str, str]:
        return {"name": self.name, "owner": self.owner,
                "process": self.process, "role": self.role}


PACKAGE_DIES: List[Die] = [
    Die("compute die", "you", "N5 (or N6)",
        "systolic array, L2, DMA, control -- the only die you tape out"),
    Die("HBM DRAM dies", "DRAM vendor", "DRAM",
        "16 stacked dies per stack; nobody designs their own DRAM"),
    Die("HBM base die", "DRAM vendor", "logic (HBM4+)",
        "TSV routing and PHY; can host customer logic since HBM4"),
    Die("interposer", "foundry / OSAT", "silicon or organic",
        "CoWoS-class; you define the floorplan, they build it"),
]


def phy_area(n_phys: int = 4, node: str = "N5") -> Dict[str, object]:
    """HBM PHY area is small. The cost of a PHY is not its area.

    ~1.4 mm2 per 2048-bit PHY at N5, so four of them are under 6 mm2 on a
    338 mm2 die -- about 2%. If the only obstacle were area this would be
    trivial. It is not: the obstacle is that nobody designs an 8 Gbit/s/pin
    SerDes PHY from scratch for a first tape-out.
    """
    per = 2.0 if node == "N7" else 1.4
    die = area_estimate(ChipConfig()).die_mm2
    total = per * n_phys
    return {
        "node": node, "per_phy_mm2": per, "n_phys": n_phys,
        "total_mm2": total, "die_mm2": die, "pct_of_die": 100 * total / die,
    }


def licensing_reality() -> List[Dict[str, object]]:
    """What is licensable, what is not, and what it costs conceptually."""
    return [
        {"item": "HBM4 PHY", "option": "licence from a PHY vendor",
         "cost": "$$$ + per-unit royalty",
         "note": "analogue; needs silicon characterisation; 2-3 year dev if "
                 "built in-house. This is the hard dependency."},
        {"item": "HBM4 controller", "option": "licence, or write it",
         "cost": "$$ licence / months of RTL",
         "note": "digital; writable by this team. The PHY is not."},
        {"item": "custom HBM base die", "option": "vendor programme",
         "cost": "NRE + huge volume commitment",
         "note": "HBM4 makes the base die a logic die, so vendors now offer "
                 "this -- to hyperscalers with multi-million-unit asks."},
        {"item": "interposer / CoWoS", "option": "foundry / OSAT service",
         "cost": "per-unit, allocation-gated",
         "note": "you design the floorplan; they build and assemble."},
        {"item": "HBM stacks", "option": "purchase",
         "cost": "~$80/GB, allocation-gated",
         "note": "always purchased. There is no build option."},
    ]


def custom_base_die() -> Dict[str, object]:
    """What a custom base die would take, and why it is not our move.

    HBM4's shift to a logic-process base die is genuinely new: it means the
    bottom of the stack can host real compute, and DRAM vendors market it as
    'custom HBM'. It is also gated on volume. For a project whose first product
    is one SKU at low volume, the commercial terms do not exist.
    """
    return {
        "technically_possible": True,
        "available_since": "HBM4",
        "who_gets_it": "hyperscalers with multi-million-unit commitments",
        "our_volume": "thousands of units in year one",
        "verdict": "not available to us commercially in this product cycle",
        "what_it_would_buy": "in-stack compute, shorter wires, lower energy "
                             "per bit -- but the compute die already exists "
                             "and does the same job better at N5",
    }


def main() -> int:
    print("=" * 80)
    print("Buy or build: what is yours in an HBM package")
    print("=" * 80)

    print("\n-- 1. four dies, one of them yours --")
    print(f"\n  {'die':<16} {'owner':<16} {'process':<18} role")
    for d in PACKAGE_DIES:
        print(f"  {d.name:<16} {d.owner:<16} {d.process:<18} {d.role}")
    print("\n  HBM is ALWAYS purchased. No version of this project fabricates")
    print("  DRAM, and no version has the DRAM vendor build the compute logic.")
    print("  'Build it into the logic die' is not one option among several --")
    print("  it describes a different product.")

    print("\n-- 2. the PHY is small, and that is a trap --")
    p = phy_area()
    print(f"\n  {p['n_phys']} x 2048-bit PHY at {p['node']}: "
          f"{p['per_phy_mm2']:.1f} mm2 each = {p['total_mm2']:.1f} mm2")
    print(f"  that is {p['pct_of_die']:.1f}% of a {p['die_mm2']:.0f} mm2 die.")
    print("\n  If area were the obstacle this would be trivial. It is not.")
    print("  An 8 Gbit/s/pin SerDes PHY is analogue: it needs silicon")
    print("  characterisation, corner data, and 2-3 years to develop. No")
    print("  first-time team builds one. This is the single hard dependency")
    print("  in the whole design.")

    print("\n-- 3. what is actually licensable --")
    print(f"\n  {'item':<22} {'option':<28} cost")
    for r in licensing_reality():
        print(f"  {r['item']:<22} {r['option']:<28} {r['cost']}")
        print(f"  {'':<22} {r['note']}")
        print()

    print("-- 4. custom HBM base die --")
    c = custom_base_die()
    print(f"\n  technically possible   {c['technically_possible']}")
    print(f"  available since        {c['available_since']}")
    print(f"  who gets it            {c['who_gets_it']}")
    print(f"  our volume             {c['our_volume']}")
    print(f"  verdict                {c['verdict']}")
    print(f"\n  {c['what_it_would_buy']}")

    print("\n-- 5. so the answer --")
    print("\n  PURCHASE. All of it: stacks, interposer service, PHY licence.")
    print("  You design and tape out exactly one die -- the compute die --")
    print("  and it talks to HBM through a licensed PHY.")
    print("\n  The one thing this project cannot do is remain 'no purchased IP'.")
    print("  A DRAM PHY is an exception the spec already records (docs/spec")
    print("  §6): it is not where your value is, everyone buys one, and")
    print("  building one is a multi-year analogue project.")
    print("\n  If 'no IP' is a hard constraint rather than a preference, the")
    print("  correct conclusion is not 'build the PHY'. It is that this")
    print("  product shape requires an IP exception, and the decision should")
    print("  be made explicitly rather than discovered during integration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
