"""Competitive position against GB300/B300 (Blackwell Ultra).

The question: can this design differentiate from, or approach, the current
state of the art? Answering it honestly means putting both parts through the
*same* model with the same arithmetic, because the easy mistake is to compare
our best case against their worst.

Reference points (2026, public):
  B300   FP8 dense 7000 TFLOPS, 288 GB HBM3e, 8 TB/s, ~1400 W TDP
  single-GPU single-stream decode: a few thousand tok/s on a medium model
  small models at high concurrency: tens of thousands tok/s aggregate

The headline finding is not the deficit -- it is that **the 128 GB capacity
decision makes HBM viable, and this module's first version missed it**. The
earlier analysis compared LPDDR5X (512 GB/s) against B300's 8 TB/s and
concluded "15.6x behind, differentiate on cost". But 128 GB of HBM3e is only
*six stacks*: 7.2 TB/s for the same capacity, 14x the LPDDR bandwidth. LPDDR
and HBM are not a capacity tradeoff at 128 GB; they are a bandwidth-per-dollar
tradeoff, and the 1 TB analysis had made HBM look impossible for a reason that
does not apply at 128 GB.

Run:  python3 -m model.competitive
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig, area_estimate, cost_estimate, tdp_estimate
from .workload import build_moe_llm

__all__ = [
    "B300",
    "ReferencePart",
    "our_part",
    "decode_rate",
    "same_model_comparison",
    "cost_per_throughput",
    "hbm_at_our_capacity",
    "GB",
]

GB = 1e9

# Public B300 / GB300 figures, 2026. TDP is the GPU, not the whole system.
B300 = {
    "name": "B300 (Blackwell Ultra)",
    "fp8_dense_tflops": 7000.0,
    "tops_int8_equiv": 7000.0,     # fp8 dense, assume 1:1 for this comparison
    "hbm_gb": 288.0,
    "bandwidth_tbs": 8.0,
    "tdp_w": 1400.0,
    "street_usd": 30000.0,
}

# DRAM pricing, rough 2026 levels. HBM is the dominant cost of a B300-class card.
LPDDR_USD_PER_GB = (3.0, 5.0)
HBM_USD_PER_GB = (60.0, 90.0)
# HBM3e reference stack, kept as the baseline this comparison was written
# against. HBM4E differs in both density and rate; see model/hbm4_design_point.py.
HBM_GB_PER_STACK = 24.0
HBM_TBPS_PER_STACK = 1.2
# HBM4's per-stack bandwidth follows from the 2048-bit interface at ~8 Gb/s,
# independent of how many GB the stack holds:
#     2048 bits * 8 Gb/s / 8 = 2.048 TB/s per stack
# The HBM3e figure above is 1.2 because its interface runs slower. Using the
# 3e rate with the 4e stack count understates bandwidth by 1.7x.
HBM4_TBPS_PER_STACK = 2.05
HBM_STACK_MM2 = 121.0
RETICLE_MM2 = 858.0


@dataclass
class ReferencePart:
    name: str
    tops: float
    hbm_gb: float
    bandwidth_tbs: float
    tdp_w: float
    usd: float

    def as_dict(self) -> Dict[str, object]:
        return {"name": self.name, "tops": self.tops, "gb": self.hbm_gb,
                "tb_s": self.bandwidth_tbs, "tdp_w": self.tdp_w,
                "usd": self.usd}


def our_part(bw_gbs: float = 512.0, dram_gb: float = 128.0) -> ReferencePart:
    """The LPDDR5X configuration: 512 GB/s, 128 GB, single die.

    THIS IS DELIBERATELY NOT THE HBM4E DESIGN POINT, and passing bw_gbs=8200
    here does not produce the HBM4E part -- it produces a wrong one. The area
    and power terms come from `area_power.py`, which models an LPDDR PHY sized
    from bandwidth; at 8.2 TB/s that gives 121 channels and a nonsense die of
    742 W. HBM's PHY is four 2048-bit interfaces on the die edge and its memory
    is in the package, neither of which this cost model represents.

    So this comparison is honest only as "LPDDR5X variant versus shipping
    parts". The HBM4E part's cost and power live in
    `model/hbm4_design_point.py`, which accounts for the package separately.
    Mixing the two -- an HBM bandwidth through an LPDDR cost model -- is the
    error this docstring exists to prevent.
    """
    cfg = ChipConfig(bw_gbs=bw_gbs, dram_gb=dram_gb)
    a = area_estimate(cfg)
    t = tdp_estimate(cfg, a.die_mm2_padded)
    c = cost_estimate(cfg, a.die_mm2_padded)
    dram_usd = dram_gb * sum(LPDDR_USD_PER_GB) / 2
    return ReferencePart(
        # The name says LPDDR5X because the cost model does. See the docstring.
        name=f"ours ({bw_gbs:.0f} GB/s LPDDR5X)",
        tops=cfg.peak_tops, hbm_gb=dram_gb, bandwidth_tbs=bw_gbs / 1e3,
        tdp_w=t["tdp_w"], usd=c.silicon_usd + dram_usd)


def decode_rate(active_params_b: float, weight_bits: float,
                bandwidth_tbs: float) -> float:
    """Tokens/s from bandwidth alone -- the ceiling for single-stream decode."""
    bytes_per_token = active_params_b * 1e9 * weight_bits / 8.0
    return bandwidth_tbs * 1e12 / bytes_per_token


def same_model_comparison(weight_bits: float = 4.0,
                          our_bw_tbs: float = 0.512
                          ) -> List[Dict[str, object]]:
    """Both parts running the SAME model. The only fair comparison.

    Any other framing lets each side pick a workload that flatters it. This
    one fixes the model and lets bandwidth decide.

    `our_bw_tbs` used to be the literal 0.512 in three places. That hardcoded
    the LPDDR5X part, so this table could not describe the HBM4E design point
    even when the rest of the project had moved to it -- and both parts were
    labelled "ours".
    """
    llm = build_moe_llm()
    act = llm.active_params() / 1e9
    ours = decode_rate(act, weight_bits, our_bw_tbs)
    theirs = decode_rate(act, weight_bits, B300["bandwidth_tbs"])
    return [
        {"model": "38B MoE (this design's target)",
         "active_b": act, "ours_tps": ours, "b300_tps": theirs,
         "ratio": theirs / ours},
        {"model": "200B MoE", "active_b": 20.0,
         "ours_tps": decode_rate(20.0, weight_bits, our_bw_tbs),
         "b300_tps": decode_rate(20.0, weight_bits, 8.0),
         "ratio": 8.0 / our_bw_tbs},
        {"model": "700B MoE", "active_b": 40.0,
         "ours_tps": decode_rate(40.0, weight_bits, our_bw_tbs),
         "b300_tps": decode_rate(40.0, weight_bits, 8.0),
         "ratio": 8.0 / our_bw_tbs},
    ]


def cost_per_throughput(weight_bits: float = 4.0) -> Dict[str, Dict]:
    """Cost per unit of decode throughput -- the axis where we can win."""
    out = {}
    for part in (our_part(), ReferencePart(
            B300["name"], B300["tops_int8_equiv"], B300["hbm_gb"],
            B300["bandwidth_tbs"], B300["tdp_w"], B300["street_usd"])):
        llm = build_moe_llm()
        act = llm.active_params() / 1e9
        tps = decode_rate(act, weight_bits, part.bandwidth_tbs)
        out[part.name] = {
            "tok_per_s": tps,
            "usd": part.usd,
            "usd_per_tps": part.usd / tps,
            "tps_per_w": tps / part.tdp_w,
            "w": part.tdp_w,
        }
    return out


def hbm_at_our_capacity(dram_gb: float = 128.0,
                        gb_per_stack: float = HBM_GB_PER_STACK,
                        label: str = "HBM3e",
                        tbps_per_stack: float = HBM_TBPS_PER_STACK
                        ) -> Dict[str, object]:
    """The option the first version of this analysis missed.

    Six HBM3e stacks hold 128 GB and deliver 7.2 TB/s -- 14x the LPDDR5X
    interface for the same capacity. The 1 TB study concluded "HBM needs 43
    stacks and six reticles, so it is a different product class", which is
    true at 1 TB and irrelevant at 128 GB.

    The interposer area is NOT simply stacks + die: they tile side by side, so
    the floorplan is roughly (die + stacks) with the die in the middle and
    stacks in two rows. Summing footprints is the pessimistic bound, which is
    the right direction for a viability check.
    """
    # Stack DENSITY is the free lever: bandwidth is set by the 2048-bit
    # interface, not by how many GB a stack holds (docs/hbm4-capacity.md §1),
    # so a denser stack holds more capacity at the same PHY count, the same
    # bandwidth, and the same footprint.
    #
    # This function used to hardcode 24 GB -- the HBM3e figure -- which at the
    # 256 GB design point reported 11 stacks and 1.96 reticles. The HBM4E part
    # is 64 GB per stack, giving 4 stacks and 0.98 reticles: ONE reticle, not
    # two. That is the difference between a standard and a stitched interposer,
    # and it was masked by a stale constant.
    stacks = int(-(-dram_gb // gb_per_stack))
    # The RATE is a per-stack property too, and it is a separate constant from
    # the density: HBM3e runs its 2048-bit interface slower than HBM4 does.
    # Using the 3e rate with a 4e stack count gave 4.8 TB/s for a part the rest
    # of the project models at 8.2.
    tbs = stacks * tbps_per_stack
    stack_mm2 = stacks * HBM_STACK_MM2
    # The die must be the one that PAIRS with this memory. `ChipConfig()` at
    # its LPDDR default gives a die carrying an LPDDR PHY, which is the wrong
    # part for an HBM interposer -- and the error is a whole 27 mm2 block.
    cfg = (ChipConfig(memory="hbm", bw_gbs=tbs * 1000.0,
                      hbm_stacks=stacks, dram_gb=dram_gb)
           if label.startswith("HBM4") else ChipConfig(dram_gb=dram_gb))
    die = area_estimate(cfg).die_mm2
    # Footprints sum: pessimistic because stacks flank the die and their
    # keep-outs can overlap in the corners.
    total_mm2 = stack_mm2 + die
    # AREA IS NOT THE BINDING CONSTRAINT -- WIDTH IS. Computing reticles from
    # area alone says a 805 mm2 layout fits one 858 mm2 reticle, but a reticle
    # is 26 x 33 mm and the layout has a SHAPE. Four 11 mm stacks plus an
    # ~19 mm die needs either 63 mm in a row or 41 mm in a square: neither fits
    # 33 mm. docs/soc-hbm.md §2 already recorded this exact error ("an earlier
    # version summed footprints and reported 1.2..."), and it was repeated here.
    #
    # So the reticle count is a FLOOR from area, and the floorplan decides the
    # rest. Reported both ways rather than pretending one number is the answer.
    reticles_by_area = total_mm2 / RETICLE_MM2
    dram_usd = dram_gb * sum(HBM_USD_PER_GB) / 2
    return {
        "label": label, "gb_per_stack": gb_per_stack,
        "stacks": stacks, "capacity_gb": stacks * gb_per_stack,
        "tb_s": tbs, "stack_mm2": stack_mm2, "interposer_mm2": total_mm2,
        "reticles_by_area": reticles_by_area,
        "reticles": reticles_by_area,
        "dram_usd": dram_usd,
        # Area-only viability. The floorplan check is separate and stricter --
        # see `floorplan_fits_one_reticle`.
        "viable_by_area": reticles_by_area <= 3.0,
    }


import math

RETICLE_W_MM = 26.0
RETICLE_H_MM = 33.0


def floorplan_fits_one_reticle(n_stacks: int, stack_side_mm: float,
                               die_side_mm: float) -> Dict[str, object]:
    """Can the die plus its stacks fit the SHAPE of one reticle?

    Area is not enough. A reticle is 26 x 33 mm, and a component that fits the
    area can still be 63 mm long. This checks the two arrangements that are
    actually used -- one row, and stacks flanking the die in a column -- against
    both orientations.

    The point is to stop the area figure being quoted as a package class.
    `docs/soc-hbm.md` §2 records that an earlier version of this analysis
    summed footprints and concluded "1.2 reticles", which is an area answer to
    a geometry question.
    """
    # EVERY layout must place all n stacks. An earlier version's "flank
    # column" was always 2 stacks wide and 2 tall regardless of n, so it
    # reported the same 41 x 22 mm footprint for 4, 6 and 11 stacks -- a
    # floorplan that does not contain the parts it is supposed to hold.
    import math
    rows = math.ceil(n_stacks / 4.0) if n_stacks > 4 else 1
    per_row = math.ceil(n_stacks / rows)
    best = None
    for label, w, h in (
            # all in one row
            ("one row", n_stacks * stack_side_mm + die_side_mm, stack_side_mm),
            # two columns of stacks flanking the die, all n placed
            ("flank column", 2 * stack_side_mm + die_side_mm,
             math.ceil(n_stacks / 2.0) * stack_side_mm),
            # stacks in rows above and below the die
            ("stacked rows", max(per_row * stack_side_mm, die_side_mm),
             rows * stack_side_mm + die_side_mm),
    ):
        # Either orientation of the reticle.
        fits = ((w <= RETICLE_W_MM and h <= RETICLE_H_MM) or
                (w <= RETICLE_H_MM and h <= RETICLE_W_MM))
        # The EXPOSURE COUNT, not a flag. Stitching runs along whichever axis
        # is too long, so the number of exposures is
        #     ceil(long_side / reticle_long_side) * ceil(short_side / reticle_short_side)
        # in the better of the two orientations.
        #
        # An earlier version returned "1.0 if it fits else 2.0", which is a
        # floor rather than a count: a 100 mm layout would also report 2 when it
        # needs 4. docs/soc-hbm.md does this correctly (62 mm / 33 mm = 1.88 ->
        # 2 columns), and the two agreed here only by coincidence.
        def exposures(a: float, b: float) -> float:
            long_side, short_side = max(a, b), min(a, b)
            return (math.ceil(long_side / RETICLE_H_MM)
                    * math.ceil(short_side / RETICLE_W_MM))
        n = min(exposures(w, h), exposures(h, w))
        entry = {"layout": label, "w_mm": w, "h_mm": h, "fits_one": fits,
                 "reticles_by_shape": float(max(1, n))}
        if best is None or entry["reticles_by_shape"] < best["reticles_by_shape"]:
            best = entry
    return best


def main() -> int:
    llm = build_moe_llm()
    act = llm.active_params() / 1e9
    ours = our_part()
    b300 = ReferencePart(B300["name"], B300["tops_int8_equiv"], B300["hbm_gb"],
                         B300["bandwidth_tbs"], B300["tdp_w"], B300["street_usd"])

    print("=" * 80)
    print("Position against B300 (Blackwell Ultra)")
    print("=" * 80)

    print("\n-- 1. the three headline numbers --")
    print(f"\n  {'':<14} {'ours':>16} {'B300':>18} {'ratio':>8}")
    print(f"  {'compute':<14} {f'{ours.tops:.0f} TOPS':>16} "
          f"{f'{b300.tops:.0f} TFLOPS fp8':>18} "
          f"{b300.tops / ours.tops:>7.1f}x")
    print(f"  {'bandwidth':<14} {f'{ours.bandwidth_tbs * 1e3:.0f} GB/s':>16} "
          f"{f'{b300.bandwidth_tbs:.1f} TB/s':>18} "
          f"{b300.bandwidth_tbs / ours.bandwidth_tbs:>7.1f}x")
    print(f"  {'capacity':<14} {f'{ours.hbm_gb:.0f} GB':>16} "
          f"{f'{b300.hbm_gb:.0f} GB':>18} {b300.hbm_gb / ours.hbm_gb:>7.1f}x")
    print(f"  {'TDP':<14} {f'{ours.tdp_w:.0f} W':>16} "
          f"{f'{b300.tdp_w:.0f} W':>18} {b300.tdp_w / ours.tdp_w:>7.1f}x")
    print(f"\n  Bandwidth is the widest gap, and decode is bandwidth-bound.")

    print("\n-- 2. same model, both parts --")
    print(f"\n  {'model':<28} {'ours':>9} {'B300':>9} {'gap':>6}")
    for r in same_model_comparison():
        print(f"  {r['model']:<28} {r['ours_tps']:>8.0f} "
              f"{r['b300_tps']:>9.0f} {r['ratio']:>5.1f}x")
    # Imported here, not at module scope: hbm4_design_point imports THIS module
    # for the HBM stack constants, so a top-level import is circular.
    from .hbm4_design_point import array_ceiling, decode_ceiling

    our_tbps = ours.bandwidth_tbs
    print(f"\n  On a 38B MoE: {decode_rate(act, 4.0, our_tbps):.0f} vs "
          f"{decode_rate(act, 4.0, 8.0):.0f} tok/s.")
    print(f"  The gap is exactly the bandwidth ratio "
          f"({B300['bandwidth_tbs'] / our_tbps:.1f}x), because decode")
    print(f"  reads the active weights and nothing else. Compute does not enter.")
    print(f"\n  WHICH PART THIS IS: the table above is the LPDDR5X variant --")
    print(f"  {our_tbps*1000:.0f} GB/s, {ours.hbm_gb:.0f} GB, {ours.tdp_w:.0f} W. The HBM4E design")
    print(f"  point (8.2 TB/s, 256 GB) is a DIFFERENT part and is costed in")
    print(f"  model/hbm4_design_point.py; it reaches {decode_ceiling(4.0):.0f} tok/s on")
    print(f"  DRAM alone and {array_ceiling(1):.0f} array-bound. Comparing either against")
    print(f"  B300 is fair; quoting one while the other is the design point is not.")
    print(f"\n  AND THE LEG BETWEEN THEM IS THE POINT. At 8.2 TB/s the DRAM-bound")
    print(f"  rate is {decode_rate(act, 4.0, 8.2):.0f} tok/s against B300's "
          f"{decode_rate(act, 4.0, 8.0):.0f} -- the bandwidth gap CLOSES.")
    print(f"  But the array only sustains {array_ceiling(1):.0f}, so the real HBM4E")
    print(f"  part decodes at {array_ceiling(1):.0f} vs B300's ~3800, a "
          f"{3800/array_ceiling(1):.1f}x gap that has")
    print(f"  nothing to do with memory. Buying bandwidth moved the bottleneck")
    print(f"  from the interface into the array, which is what docs/hbm4-design-point.md")
    print(f"  section 1 says and what this table could not previously show.")

    print("\n-- 3. where we actually win: cost --")
    print(f"\n  {'':<20} {'tok/s':>8} {'$':>10} {'$/tok/s':>10} {'tok/s/W':>9}")
    cp = cost_per_throughput()
    for name, r in cp.items():
        print(f"  {name:<20} {r['tok_per_s']:>8.0f} {r['usd']:>10,.0f} "
              f"{r['usd_per_tps']:>10.2f} {r['tps_per_w']:>9.1f}")
    names = list(cp)
    mine, theirs = cp[names[0]], cp[names[1]]
    cheaper = theirs["usd_per_tps"] / mine["usd_per_tps"]
    print(f"\n  Cost per tok/s: {cheaper:.1f}x cheaper than B300. That is not a")
    print(f"  rounding error -- it is the business case. Most of B300's")
    print(f"  ${b300.usd:,.0f} is DRAM: 288 GB of HBM3e at $60-90/GB is")
    print(f"  ${288 * 60:,.0f}-{288 * 90:,.0f}, i.e. 58-86% of the card. 128 GB of")
    print(f"  LPDDR5X at $3-5/GB is ${128 * 3:,.0f}-{128 * 5:,.0f}.")
    print(f"  (Ours is silicon + DRAM only -- no package, board, or test.)")

    print("\n-- 4. the thing this analysis first missed --")
    h = hbm_at_our_capacity()
    print(f"\n  128 GB of HBM3e is only {h['stacks']} stacks.")
    print(f"  Interposer: {h['stack_mm2']:.0f} mm2 of stacks + the compute die ="
          f" {h['interposer_mm2']:.0f} mm2,")
    print(f"  or {h['reticles']:.1f} reticles -- within what B200-class parts already")
    print(f"  build. Bandwidth: {h['tb_s']:.1f} TB/s, versus {ours.bandwidth_tbs * 1e3:.0f} GB/s "
          f"for LPDDR5X.")
    print(f"\n  During the 1 TB study I concluded HBM was a different product")
    print(f"  class because it needed 43 stacks and six reticles. That is true")
    print(f"  at 1 TB and FALSE at 128 GB. HBM at 128 GB costs")
    print(f"  ${h['dram_usd']:,.0f} of DRAM against ${128 * 4:,.0f} for LPDDR, and buys")
    print(f"  {h['tb_s'] / ours.bandwidth_tbs:.0f}x the decode rate. It is a real option, not a")
    print(f"  hypothetical one.")

    print("\n-- 5. so: differentiate or approach? --")
    print("\n  With LPDDR5X as specced, the answer is DIFFERENTIATE, on cost:")
    print(f"    {cp[names[0]]['usd_per_tps']:.1f}x cheaper per tok/s, "
          f"{ours.tdp_w:.0f} W vs {b300.tdp_w:.0f} W, {ours.tops / 1000:.1f} vs "
          f"{b300.tops / 1000:.0f} PFLOPS.")
    print("    That is a credible product for cost-sensitive deployment.")
    print("\n  With HBM3e at 128 GB, the answer becomes APPROACH:")
    hbm_bw = h["tb_s"]
    print(f"    {decode_rate(act, 4.0, hbm_bw):.0f} tok/s on a 38B MoE, "
          f"{(h['tb_s'] / 8.0) * 100:.0f}% of B300's bandwidth,")
    print(f"    at maybe a quarter of its price. Compute would then bind for")
    print(f"    prefill and image generation -- which is where the 5x TOPS gap")
    print(f"    starts to matter.")
    print("\n  The honest summary: the bandwidth gap is survivable at 128 GB")
    print("  with HBM, and that reframes the project. What it does not fix is")
    print("  the compute gap for prefill/image work.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
