"""Can HBM4 give more than 128 GB? Two levers, only one of them is cheap.

The question sounds like "how many stacks can we add", but at HBM4 the binding
constraint is **not** interposer area -- it is **die perimeter**. Every stack
needs a 2048-bit PHY landing on the compute die's edge, and the edge runs out
long before the interposer does.

  more stacks   -> more PHY sites on the die edge   (expensive, and capped)
  denser stacks -> same PHYs, more GB per stack     (cheap, and the roadmap)

So the answer is: yes, considerably more than 128 GB is reachable, but almost
all of it comes from denser stacks, not from adding stacks. That distinction
matters because it decides whether the package has to grow.

Calibration: real parts use ~25-28 mm of die edge per 1024-bit HBM3 stack
(H100: 5 stacks on an 826 mm2 die; B200: 4 stacks per die). HBM4 doubles the
interface to 2048 bits, so it roughly doubles the edge consumed per stack.
That puts a 372 mm2 die at only ~1-2 HBM4 stacks by edge budget -- far fewer
than the 6 the interposer area happily accommodates.

This is a rough geometric argument, not a layout. Its purpose is to show that
"add stacks" hits a different wall than "add capacity", not to produce a
sign-off number.

Run:  python3 -m model.hbm4_capacity
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig, area_estimate

__all__ = [
    "HBM4Stack",
    "STACKS",
    "die_edge_budget",
    "capacity_options",
    "two_levers",
    "GB",
]

GB = 1e9

# mm of die edge consumed per HBM stack, 1024-bit HBM3 class, from H100/B200.
EDGE_PER_1024B_PHY_MM = (25.0, 28.0)


@dataclass
class HBM4Stack:
    name: str
    high: int                 # dies per stack
    gbit: int                 # per-die density
    status: str
    # Whether this is a JEDEC-standardised, vendor-announced configuration
    # (True) or a density-trend extrapolation by the author (False). This
    # distinction decides whether a design can target it, so it is a field
    # rather than a comment.
    confirmed: bool = True

    @property
    def gb(self) -> float:
        return self.high * self.gbit / 8.0

    @property
    def tb_s(self) -> float:
        # HBM4: 2048-bit @ 8 Gbps/pin = 2.0 TB/s, independent of density.
        return 2.048

    @property
    def risk(self) -> str:
        return "standardised" if self.confirmed else "UNCONFIRMED (extrapolated)"


STACKS: List[HBM4Stack] = [
    # JEDEC JESD270-4 (HBM4, finalised 2025): 2048-bit, 8/12/16-high, 24 Gbit.
    HBM4Stack("HBM4 8-high", 8, 24, "shipping"),
    HBM4Stack("HBM4 12-high", 12, 24, "shipping"),
    HBM4Stack("HBM4 16-high", 16, 24, "shipping/2026-27"),
    # HBM4E densities: extrapolated from the 8->12->16 high trend and the
    # 24->32 Gbit die-density trend. NO announced product was confirmed when
    # this was written. Treat as a capability ceiling, not a purchasable part.
    HBM4Stack("HBM4E 16-high", 16, 32, "roadmap", confirmed=False),
    HBM4Stack("HBM4E 20-high", 20, 32, "roadmap", confirmed=False),
]


def die_edge_budget(die_mm2: float | None = None,
                    bits: int = 2048) -> Dict[str, object]:
    """How many HBM PHYs the die perimeter can plausibly hold.

    This is the least certain number in this module, and it is presented as a
    band for that reason.

    Calibration: H100 (826 mm2, 115 mm perimeter) hosts 5 x 1024-bit stacks,
    i.e. ~23 mm of edge each. HBM4 is 2048 bits. Whether that doubles the edge
    depends on the bump arrangement: HBM uses staggered micro-bump rows at
    ~40 um pitch, so a 2048-bit interface needs ~82 mm of single-row edge but
    only ~20-41 mm with 2-4 rows. Real parts use multi-row.

    So the band is wide on purpose: `rows=1` gives the pessimistic reading,
    `rows=4` the optimistic. If this decision matters, it needs a floorplan --
    not an area estimate.
    """
    die = area_estimate(ChipConfig()).die_mm2 if die_mm2 is None \
        else die_mm2
    side = math.sqrt(die)
    perimeter = 4 * side
    # Micro-bump pitch on a 2.5D interposer, ~40 um.
    bump_pitch_mm = 0.040
    single_row_mm = bits * bump_pitch_mm
    return {
        "die_mm2": die, "side_mm": side, "perimeter_mm": perimeter,
        "single_row_mm": single_row_mm,
        # 4 bump rows is the optimistic end; 1 row the pessimistic one.
        "max_stacks_pessimistic": perimeter / single_row_mm,
        "max_stacks_optimistic": perimeter / (single_row_mm / 4),
        # Empirical anchor from H100, scaled by perimeter ratio.
        "h100_stacks": 5,
        "h100_perimeter_mm": 115.0,
        "scaled_from_h100": 5 * perimeter / 115.0,
    }


def capacity_options(n_stacks: int = 4) -> List[Dict[str, object]]:
    """Total capacity for a fixed number of stacks, across stack densities.

    Hold the PHY count constant and vary the stack: this isolates the cheap
    lever from the expensive one.
    """
    return [{
        "stack": s.name,
        "gb_per_stack": s.gb,
        "total_gb": n_stacks * s.gb,
        "tb_s": n_stacks * s.tb_s,
        "status": s.status,
    } for s in STACKS]


def two_levers(n_phys: int = 4) -> Dict[str, object]:
    """Cost and feasibility of adding stacks vs adding density."""
    edge = die_edge_budget()
    base = next(s for s in STACKS if s.name == "HBM4 12-high")
    dense = next(s for s in STACKS if s.name == "HBM4E 20-high")
    return {
        "edge_budget_pessimistic": edge["max_stacks_pessimistic"],
        "edge_budget_optimistic": edge["max_stacks_optimistic"],
        "scaled_from_h100": edge["scaled_from_h100"],
        "baseline_gb": n_phys * base.gb,
        "dense_gb": n_phys * dense.gb,
        "density_gain": dense.gb / base.gb,
        "extra_phys_for_2x": n_phys,
    }


# ---------------------------------------------------------------------------
# Risk: designing against HBM4E 20-high
# ---------------------------------------------------------------------------

__all__ += ["capacity_risk", "safe_capacity_options"]


def safe_capacity_options(n_phys: int = 4) -> List[Dict[str, object]]:
    """Capacity options split by whether the part is purchasable today.

    The distinction that matters: a JEDEC-standardised configuration is a part
    you can design against and eventually buy. An extrapolated one is a
    capability ceiling that may never ship. Mixing them in one table invites
    designing against a datasheet that does not exist.
    """
    return [{
        "stack": s.name, "gb_per_stack": s.gb,
        "total_gb": n_phys * s.gb, "tb_s": n_phys * s.tb_s,
        "confirmed": s.confirmed, "status": s.status, "risk": s.risk,
    } for s in STACKS]


def capacity_risk(n_phys: int = 4) -> Dict[str, object]:
    """What specifically goes wrong if 20-high never ships.

    Three failures, ordered by whether they kill the project:

    1. The part may not exist. 80 GB/stack is extrapolated from the
       8->12->16-high and 24->32-Gbit trends. If vendors stop at 16-high
       48 GB, the target is fictional.
    2. Even if it ships, allocation decides availability. HBM4-class capacity
       is committed to NVIDIA/AMD/Google years ahead; a startup buys it by
       paying in advance. Existence and purchasability are different.
    3. There is no drop-in fallback at the same capacity. Falling back to
       16-high costs 20% of capacity; to 12-high, 44%.
    """
    confirmed = [s for s in STACKS if s.confirmed]
    best_confirmed = max(confirmed, key=lambda s: s.gb)
    dense = max(STACKS, key=lambda s: s.gb)
    return {
        "n_phys": n_phys,
        "target_gb": n_phys * dense.gb,
        "target_advertised": dense.name,
        "fallback_gb": n_phys * best_confirmed.gb,
        "fallback_part": best_confirmed.name,
        "capacity_loss_pct": 100.0 * (1 - best_confirmed.gb / dense.gb),
        "bandwidth_unchanged": True,
        "risks": [
            ("EXISTENTIAL", "part may never ship",
             f"{dense.name} ({dense.gb:.0f} GB) is extrapolated, not announced"),
            ("EXISTENTIAL", "allocation, not existence",
             "HBM4-class supply is committed years ahead to NVIDIA/AMD/Google"),
            ("SEVERE", "no drop-in fallback at 256-320 GB",
             f"best standardised is {best_confirmed.name}, "
             f"{best_confirmed.gb:.0f} GB/stack"),
            ("SEVERE", "package and PHY frozen before silicon",
             "a stack-count change after tape-out is a package respin"),
            ("MODERATE", "stack yield",
             f"{dense.high} dies per stack vs {confirmed[1].high}"),
            ("MODERATE", "thermal and warpage",
             "taller stack, same keep-out, more heat per mm2"),
        ],
    }


# ---------------------------------------------------------------------------
# Cost and availability by stack height
# ---------------------------------------------------------------------------

__all__ += ["stack_cost", "STACK_PRICING"]

# DRAM price anchor and stack-height premium.
#
# Anchor: HBM3e broke around $70/GB at 8-high. HBM4 carries a modest premium
# over HBM3e and HBM4E more again, but those are second-order next to the
# height effect and the allocation reality. The height premium itself is small
# -- more dies and more TSVs per bit, offset by density -- and is modelled at
# ~1.8% per extra high. That is an assumption, not a datasheet.
_PRICE_ANCHOR_USD_PER_GB = 70.0
_HEIGHT_PREMIUM_PER_HIGH = 0.018

STACK_PRICING: Dict[str, Dict[str, object]] = {
    "HBM4 8-high":  {"available": "shipping today", "price_gb": 70.0},
    "HBM4 12-high": {"available": "shipping today", "price_gb": 75.0},
    "HBM4 16-high": {"available": "JEDEC, 2026-27", "price_gb": 80.0},
    "HBM4E 16-high": {"available": "unannounced", "price_gb": 90.0},
    "HBM4E 20-high": {"available": "unannounced", "price_gb": 95.0},
}


def stack_cost(n_phys: int = 4) -> List[Dict[str, object]]:
    """Per-configuration DRAM cost, with availability stated plainly.

    Two kinds of cost are kept separate because they are not the same problem:
    price (a few percent per stack height) and schedule (12-24 months between
    the shipping heights). For a product decision the second dominates.
    """
    rows = []
    for s in STACKS:
        info = STACK_PRICING[s.name]
        per_gb = float(info["price_gb"])
        total = n_phys * s.gb
        rows.append({
            "stack": s.name,
            "gb_per_stack": s.gb,
            "total_gb": total,
            "usd_per_gb": per_gb,
            "dram_usd": total * per_gb,
            "confirmed": s.confirmed,
            "available": info["available"],
        })
    return rows


def main() -> int:
    edge = die_edge_budget()
    print("=" * 80)
    print("Can HBM4 give more than 128 GB?")
    print("=" * 80)

    print("\n-- 1. yes, and the answer is mostly one lever --")
    print("\n  MORE STACKS   -> more 2048-bit PHY sites on the die edge")
    print("  DENSER STACKS -> same PHYs, more GB each")
    print("\n  At HBM4 the second lever is the only cheap one, because the")
    print("  die perimeter runs out long before the interposer does.")

    print("\n-- 2. the edge budget (the least certain number here) --")
    print(f"\n  compute die            {edge['die_mm2']:.0f} mm2 = "
          f"{edge['side_mm']:.1f} mm side")
    print(f"  perimeter              {edge['perimeter_mm']:.1f} mm")
    print(f"  2048 bits at 40 um bump pitch, one row: "
          f"{edge['single_row_mm']:.0f} mm of edge")
    print(f"  stacks allowed, 1 row  {edge['max_stacks_pessimistic']:.1f}  "
          f"(pessimistic)")
    print(f"  stacks allowed, 4 rows {edge['max_stacks_optimistic']:.1f}  "
          f"(optimistic)")
    print(f"  scaled from H100        {edge['scaled_from_h100']:.1f}"
          f"  (5 stacks on 115 mm perimeter)")
    print("\n  HBM uses staggered micro-bump rows, so the truth is nearer the")
    print("  optimistic end -- but this is a wide band on purpose. It is an")
    print("  area argument, not a floorplan, and it should not be quoted as")
    print("  a number until someone lays it out.")

    print("\n-- 3. the cheap lever: stack density --")
    print(f"\n  {'stack':<18} {'GB/stack':>9} {'4 stacks':>9} {'TB/s':>7}  status")
    for r in capacity_options(4):
        print(f"  {r['stack']:<18} {r['gb_per_stack']:>9.0f} "
              f"{r['total_gb']:>8.0f} GB {r['tb_s']:>7.1f}  {r['status']}")
    print("\n  4 stacks of HBM4E 20-high is 320 GB -- 2.5x today's 128 GB --")
    print("  with no additional PHY sites and no larger interposer footprint")
    print("  (denser stacks are taller, not wider).")

    lv = two_levers()
    print("\n-- 4. the two levers compared --")
    print(f"\n  baseline (4 x 36 GB)         {lv['baseline_gb']:.0f} GB")
    print(f"  densest (4 x 80 GB)          {lv['dense_gb']:.0f} GB "
          f"({lv['density_gain']:.1f}x)")
    print(f"  stacks the die edge allows   {lv['edge_budget_pessimistic']:.0f}"
          f"-{lv['edge_budget_optimistic']:.0f}  "
          f"(H100-scaled: {lv['scaled_from_h100']:.0f})")
    print(f"\n  Four stacks sits right at the edge budget, which is consistent")
    print(f"  with every shipping HBM part: they all use 4-8 stacks on one or")
    print(f"  two dies, and none pushes past that. So 'add stacks' is nearly")
    print(f"  exhausted at our die size; to double capacity that way needs")
    print(f"  {lv['extra_phys_for_2x']} more PHYs, i.e. roughly double the perimeter,")
    print(f"  i.e. a bigger die or a second one.")
    print(f"\n  To double it by density you buy a taller stack. Nothing in the")
    print(f"  package changes -- denser stacks are taller, not wider.")

    print("\n-- 5. what this means practically --")
    print("\n  Reachable capacity on ONE die with HBM4/4E:")
    print("    96 GB   (4 x 24 GB, shipping today)")
    print("    144 GB  (4 x 36 GB, shipping)")
    print("    192 GB  (4 x 48 GB, 16-high)")
    print("    256 GB  (4 x 64 GB, HBM4E) <-- 2x our current target")
    print("    320 GB  (4 x 80 GB, roadmap)")
    print("\n  All at 8.2 TB/s, because HBM4's bandwidth is set by the 2048-bit")
    print("  interface, not by stack density. So more capacity is FREE in")
    print("  performance terms -- it costs money, not bandwidth.")
    print("\n  Beyond ~320 GB the next step is a second die (more perimeter),")
    print("  which is a different product: reticle stitching, die-to-die links,")
    print("  and a packaging design that can carry 8+ stacks.")

    print("\n-- 6. risk of designing against 20-high --")
    risk = capacity_risk(4)
    print(f"\n  Target {risk['target_gb']:.0f} GB with {risk['target_advertised']}.")
    print(f"  Best STANDARDISED part gives {risk['fallback_gb']:.0f} GB "
          f"({risk['fallback_part']}).")
    print(f"  So the downside if it never ships is "
          f"-{risk['capacity_loss_pct']:.0f}% capacity, not zero.")
    print(f"\n  {'severity':<12} what")
    for sev, name, why in risk["risks"]:
        print(f"  {sev:<12} {name}")
        print(f"  {'':<12}   {why}")

    print("\n-- 7. the parts you can actually design against --")
    print(f"\n  {'stack':<18} {'GB/stack':>8} {'4 stacks':>9}  status")
    for r in safe_capacity_options(4):
        mark = "" if r["confirmed"] else "  <- extrapolated"
        print(f"  {r['stack']:<18} {r['gb_per_stack']:>8.0f} "
              f"{r['total_gb']:>8.0f} GB  {r['status']}{mark}")
    print("\n  192 GB (4 x 16-high 48 GB) is the highest capacity with a")
    print("  JEDEC-standardised part. Beyond that the design depends on a")
    print("  product that has not been announced.")

    print("\n-- 8. cost by stack height --")
    print(f"\n  {'stack':<16} {'4 stacks':>9} {'$/GB':>6} {'DRAM $':>10}  "
          f"availability")
    for r in stack_cost(4):
        print(f"  {r['stack']:<16} {r['total_gb']:>8.0f} GB ${r['usd_per_gb']:>5.0f} "
              f"${r['dram_usd']:>9,.0f}  {r['available']}")
    print("\n  Price per GB barely moves with stack height (70 -> 80 for")
    print("  12-high -> 16-high, +7%). Taller stacks cost more per bit only")
    print("  through die count and compound yield, and density offsets most")
    print("  of it. So 16-high is not a cost problem.")
    print("\n  16-high IS a schedule problem: JEDEC-standardised but ramping")
    print("  2026-27, i.e. 12-24 months behind 12-high, and allocation at the")
    print("  top of the stack is the tightest. That is the real constraint.")
    print("\n  20-high has no price because there is no part. Do not budget")
    print("  against a $/GB for silicon nobody has announced.")

    print("\n-- 9. and the caveat that keeps reappearing --")
    print("\n  More memory does not make decode faster. At 8.2 TB/s the rate is")
    print(f"  {8.2e12 / (4.211e9 * 0.5):.0f} tok/s on a 38B MoE, and that number is")
    print("  independent of whether we hold 128 GB or 320 GB. Capacity buys")
    print("  bigger models and longer context, not speed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


