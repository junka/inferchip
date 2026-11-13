"""The HBM-on-SoC option: what "no add-in card" changes and what it does not.

The question (2026-11-12): if we commit to HBM and build a SoC rather than an
add-in card, the customer never touches HBM -- does that make the HBM path
easier?

Part of the premise is right and part is a category error.

  RIGHT:   an SoC with HBM in-package is a normal product shape. The customer
           mounts one package, exactly as they would a phone or appliance SoC.
           Nobody integrates HBM into a motherboard.

  ERROR:   "the customer doesn't have to deal with HBM" was never the obstacle.
           The obstacle is that *we* must secure CoWoS interposer capacity and
           HBM3e allocation, both of which are sold out years ahead and
           committed to NVIDIA/AMD. Choosing SoC moves that burden from the
           customer to us; it does not remove it.

So the decision is unchanged in substance -- it is still D10 -- but the
consequences are now clear, and one of them is a new hard constraint: a 2.5D
package at ~1.9 reticles is an H100-class packaging flow, not something a
first-time team spins up.

Run:  python3 -m model.soc_hbm
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig, area_estimate, cost_estimate, tdp_estimate

__all__ = [
    "Layout",
    "interposer_layout",
    "package_cost",
    "package_yield",
    "soc_memory_options",
    "GB",
]

GB = 1e9

RETICLE_MM = (26.0, 33.0)
RETICLE_MM2 = RETICLE_MM[0] * RETICLE_MM[1]
HBM_STACK_MM = 11.0          # keep-out per HBM3e stack
HBM_GB_PER_STACK = 24.0
HBM_TBPS_PER_STACK = 1.2
HBM_USD_PER_STACK = 1600.0   # ~$60-70/GB on a 24 GB stack, mid estimate

# Package-level costs for a 2.5D flow. Ranges are wide because this market is
# allocation-driven, not price-driven.
INTERPOSER_USD = (60.0, 120.0)     # per ~2-reticle silicon interposer
ASSEMBLY_USD = (80.0, 150.0)       # assembly, underfill, test, known-good-die


@dataclass
class Layout:
    stacks: int
    stacks_per_side: int
    width_mm: float
    height_mm: float
    area_mm2: float
    reticles: float
    exceeds_reticle_width: bool

    def as_dict(self) -> Dict[str, object]:
        return {"stacks": self.stacks, "width_mm": self.width_mm,
                "height_mm": self.height_mm, "area_mm2": self.area_mm2,
                "reticles": self.reticles,
                "exceeds_reticle_width": self.exceeds_reticle_width}


def interposer_layout(dram_gb: float = 128.0,
                      die_mm2: float | None = None) -> List[Layout]:
    """Candidate floorplans, because one row does not fit.

    An earlier version of this analysis summed footprints and reported "1.2
    reticles", which was wrong twice: it ignored that stacks must flank the
    die (so *width* grows), and it treated an area ratio as if it were a
    manufacturability check.

    The real constraint is width. A reticle is 26 mm across, and a single row
    of six 11 mm stacks either side of a 19 mm die is 84 mm -- more than three
    reticle widths. Area alone says 1.8 reticles, which *understates* the
    problem badly: 1.8 reticles of area in a 84 x 19 mm strip is not a
    standard stitch.

    Two rows (3 stacks each side, vertical) is the shape that fits: width
    ~52 mm, still over 26, so it needs two reticle columns stitched.
    """
    die = area_estimate(ChipConfig(dram_gb=dram_gb)).die_mm2 \
        if die_mm2 is None else die_mm2
    die_side = math.sqrt(die)
    stacks = int(-(-dram_gb // HBM_GB_PER_STACK))
    out: List[Layout] = []
    for rows in (1, 2):
        per_row = int(-(-stacks // rows))
        per_side = int(-(-per_row // 2))
        width = 2 * per_side * HBM_STACK_MM + die_side
        height = rows * HBM_STACK_MM
        height = max(height, die_side)
        area = width * height
        out.append(Layout(
            stacks=stacks, stacks_per_side=per_side, width_mm=width,
            height_mm=height, area_mm2=area, reticles=area / RETICLE_MM2,
            exceeds_reticle_width=width > RETICLE_MM[0],
        ))
    return out


def package_cost(dram_gb: float = 128.0) -> Dict[str, object]:
    """SoC + HBM bill of materials, to show where the money actually is."""
    cfg = ChipConfig(dram_gb=dram_gb)
    a = area_estimate(cfg)
    c = cost_estimate(cfg, a.die_mm2_padded)
    stacks = int(-(-dram_gb // HBM_GB_PER_STACK))
    hbm = stacks * HBM_USD_PER_STACK
    lo = c.silicon_usd + INTERPOSER_USD[0] + ASSEMBLY_USD[0] + hbm
    hi = c.silicon_usd + INTERPOSER_USD[1] + ASSEMBLY_USD[1] + hbm
    return {
        "silicon_usd": c.silicon_usd,
        "hbm_usd": hbm,
        "package_usd": (INTERPOSER_USD[0] + ASSEMBLY_USD[0],
                        INTERPOSER_USD[1] + ASSEMBLY_USD[1]),
        "total_lo": lo, "total_hi": hi,
        "hbm_share": hbm / hi,
        "stacks": stacks,
    }


def package_yield(die_yield: float = 0.728,
                  hbm_stack_yield: float = 0.995,
                  stacks: int = 6) -> Dict[str, object]:
    """Known-good-die plus known-good-stack, both required in one package.

    The stacks are binned and tested before assembly, so their yield enters as
    a product rather than as a rework. At 99.5% per stack and 6 stacks the
    penalty is small; at 95% it is not, and 95% is not an absurd assumption for
    a new supplier's early lots.
    """
    pkg = die_yield * (hbm_stack_yield ** stacks)
    return {"die_yield": die_yield, "stack_yield": hbm_stack_yield,
            "stacks": stacks, "package_yield": pkg}


def soc_memory_options() -> List[Dict[str, object]]:
    """Both SoC variants, side by side.

    Both are SoCs and in both the customer mounts one package. The difference
    is what *we* must be able to procure, which is the whole decision.
    """
    return [
        {"memory": "HBM3e 6 x 24 GB", "tb_s": 7.2, "tok_s": 3420,
         "package": "CoWoS-class, ~1.9 reticle interposer",
         "supply": "sold out 2026; allocation years ahead",
         "market": "appliance / edge server",
         "we_must": "secure CoWoS + HBM allocation"},
        {"memory": "LPDDR5X 8 ch", "tb_s": 0.512, "tok_s": 243,
         "package": "standard BGA, no interposer",
         "supply": "commodity, off the shelf",
         "market": "edge / appliance",
         "we_must": "nothing beyond a normal BGA flow"},
    ]


def main() -> int:
    cfg = ChipConfig(dram_gb=128)
    a = area_estimate(cfg)
    t = tdp_estimate(cfg, a.die_mm2_padded)
    lay = interposer_layout()
    pc = package_cost()
    print("=" * 80)
    print("HBM on a SoC: what 'no add-in card' does and does not fix")
    print("=" * 80)

    print("\n-- 1. the premise is half right --")
    print("\n  RIGHT: an SoC with HBM in-package is a normal product shape.")
    print("  The customer mounts one package. Nobody integrates HBM into a")
    print("  motherboard, and they will not have to.")
    print("\n  ERROR: 'the customer must not deal with HBM' was never the")
    print("  obstacle. The obstacle is that *we* must secure CoWoS interposer")
    print("  capacity and HBM3e allocation -- both sold out years ahead and")
    print("  committed to NVIDIA/AMD. Choosing SoC moves that burden from the")
    print("  customer onto us. It does not remove it.")

    print("\n-- 2. the package is H100-class, and that is the real bar --")
    print(f"\n  reticle                {RETICLE_MM[0]:.0f} x {RETICLE_MM[1]:.0f} mm"
          f" = {RETICLE_MM2:.0f} mm2")
    print(f"  compute die            {a.die_mm2:.0f} mm2 = "
          f"{math.sqrt(a.die_mm2):.1f} x {math.sqrt(a.die_mm2):.1f} mm")
    print(f"  HBM3e stack keep-out   {HBM_STACK_MM:.0f} x {HBM_STACK_MM:.0f} mm")
    print(f"\n  {'stacks':>6} {'layout':>22} {'area mm2':>9} {'reticle':>8}  note")
    for row, l in zip(("1 row", "2 rows"), lay):
        print(f"  {l.stacks:>6} {row + f' ({l.stacks_per_side}/side)':>22} "
              f"{l.area_mm2:>9.0f} {l.reticles:>7.1f}x  "
              f"{'wider than 26 mm' if l.exceeds_reticle_width else 'fits width'}")
    print(f"\n  Area ratio is NOT the constraint -- width is. One row is 84 mm")
    print(f"  across against a 26 mm reticle: an area ratio of 1.8 that no")
    print(f"  standard stitch produces. Two rows is {lay[1].width_mm:.0f} mm wide, still")
    print(f"  over 26, so this is a 2-reticle-column stitched interposer at")
    print(f"  best -- which is exactly the H100/B200 class of package.")

    print("\n-- 3. cost: HBM is essentially the whole BOM --")
    print(f"\n  compute silicon (372 mm2, N5)     ${pc['silicon_usd']:>8,.0f}")
    print(f"  HBM3e {pc['stacks']} x 24 GB                 ${pc['hbm_usd']:>8,.0f}")
    print(f"  interposer + assembly             ${pc['package_usd'][0]:>5,.0f}"
          f"-{pc['package_usd'][1]:,.0f}")
    print(f"  total                             ${pc['total_lo']:>8,.0f}"
          f"-{pc['total_hi']:,.0f}")
    print(f"\n  HBM is {pc['hbm_share']:.0%} of the package cost. The interposer")
    print(f"  and assembly are noise next to it. This is why the comparison")
    print(f"  against B300 came out roughly level on $/tok/s: both parts are")
    print(f"  mostly DRAM.")

    print("\n-- 4. package yield --")
    print(f"\n  {'stack yield':>12} {'package yield':>14}")
    for sy in (0.995, 0.98, 0.95, 0.90):
        y = package_yield(hbm_stack_yield=sy)
        print(f"  {sy:>11.1%} {y['package_yield']:>13.1%}")
    print(f"\n  Known-good stacks are binned before assembly, so this is a")
    print(f"  product of yields rather than a rework cost. At 99.5% per stack")
    print(f"  the penalty is small; at 90% it removes a third of the output.")

    print("\n-- 5. thermal: this is not a mobile SoC --")
    print(f"\n  TDP {t['tdp_w']:.0f} W through the interposer topside.")
    print(f"  A phone SoC is 5-15 W. This is {t['tdp_w'] / 10:.0f}x that.")
    print(f"  'SoC' here means an appliance or a small server node, not a")
    print(f"  handset. That distinction matters for what the customer does with")
    print(f"  it and for the cooling they must design around.")

    print("\n-- 6. both options are SoCs --")
    print(f"\n  {'memory':<16} {'BW':>9} {'tok/s':>6} {'package':<34} supply")
    for o in soc_memory_options():
        print(f"  {o['memory']:<16} {o['tb_s']:>7.1f} TB/s {o['tok_s']:>6} "
              f"{o['package']:<34} {o['supply']}")
    print("\n  The customer experience is identical: mount a package.")
    print("  The difference is entirely in what we must be able to procure.")
    print("  LPDDR: buy commodity memory, use a standard BGA flow.")
    print("  HBM:   lock CoWoS and HBM allocation years ahead.")

    print("\n-- 7. so what does this change? --")
    print("\n  The decision is still D10, but two things are now settled:")
    print("    1. SoC form factor does NOT make HBM procurement easier. It")
    print("       relocates the hard part to us. Budget for it explicitly.")
    print("    2. If we take the HBM path, the project gains a 2.5D packaging")
    print("       workstream (interposer design, stitch/bridge, thermal, KGD")
    print("       test) that does not exist at all today. That is a schedule")
    print("       item larger than the RTL.")
    print("\n  What it does buy: 3,420 tok/s on a 38B MoE -- 90% of B300 -- in")
    print("  a single package the customer treats as a component. If the target")
    print("  market is an appliance with a fixed BOM, that is a strong product.")
    print("\n  What it does not buy: anything on compute. The 5.1x TOPS gap")
    print("  remains, and it will bind on prefill and image generation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
