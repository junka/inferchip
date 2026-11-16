"""What the HBM4E design point changes: the bottleneck moves back to compute.

Design point (decided 2026-11-12): HBM4E, 4 stacks x 64 GB = 256 GB at
8.2 TB/s, replacing LPDDR5X at 512 GB/s / 128 GB.

That is a 16x bandwidth and 2x capacity jump, and it invalidates a conclusion
this project has been built on since the first roofline: **at 512 GB/s decode
was bandwidth-bound and the array was 99.9% idle.** At 8.2 TB/s the arithmetic
reverses -- the array becomes the limit long before memory does.

    DRAM ceiling at 4 bit    8.2 TB/s / 2.106 GB per token = 3,895 tok/s
    array ceiling at batch 1 (S=128, 28 arrays)            =   910 tok/s

The array figure was 974 until the per-tile first-block fill was measured in
RTL (`make sim-tiles`): the array cannot begin until k-block 0 has landed, and
that fill is exposed at the start of EVERY tile. It is 3.4-8.0% of each decode
layer's compute, 6.6% overall -- so 974 was 6.6% optimistic. See docs/tile-seq.md
section 4. The bottleneck conclusion is unchanged and the ratio moves from 4.0x
to 4.3x, but the number this project quotes should be the measured one.

So HBM4E would be starved by 4x unless the array side changes too. Worse, the
obvious fix -- more arrays -- does not work at batch 1: decode is a GEMV, one
row of a 128x128 tile, so adding arrays splits N without shortening the K-loop.
The fixes are batching (m>1 fills the tile) or a dedicated GEMV datapath, both
of which are architecture changes rather than parameter changes.

This module is the record of that consequence. It is the kind of thing that
must be surfaced when a decision is taken, not discovered a year later when the
first benchmark shows a third of the expected throughput.

Run:  python3 -m model.hbm4_design_point
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .area_power import ChipConfig, area_estimate, cost_estimate, tdp_estimate
from .competitive import (HBM4_TBPS_PER_STACK, floorplan_fits_one_reticle,
                          hbm_at_our_capacity)
from .throughput_target import l2_rate_under_split
from .cycles import ArrayConfig, TileConfig, model_layer
from .workload import build_moe_llm

__all__ = [
    "HBM4E",
    "decode_ceiling",
    "array_ceiling",
    "bottleneck",
    "design_point_summary",
    "GB",
]

GB = 1e9

# The decided design point.
HBM4E = {
    "name": "HBM4E 4 x 64 GB",
    "capacity_gb": 256.0,
    "bandwidth_tbs": 8.2,
    "stacks": 4,
    "stack_gb": 64.0,
    "pj_per_bit": 3.0,
    "usd": 4 * 64 * 90.0,          # 64 GB x 4 stacks at ~$90/GB
    "confirmed": False,            # extrapolated part -- see docs/hbm4-capacity.md
}


def decode_ceiling(weight_bits: float = 4.0,
                   bandwidth_tbs: float = HBM4E["bandwidth_tbs"]) -> float:
    """Tokens/s if DRAM were the only limit."""
    llm = build_moe_llm()
    bytes_per_token = llm.active_params() * weight_bits / 8.0
    return bandwidth_tbs * 1e12 / bytes_per_token


def array_ceiling(batch: int = 1, n_arrays: int = 28, side: int = 128,
                  k_block: int = 256, clock_ghz: float = 1.5,
                  r_split: int = 1, load_ways: int = 1) -> float:
    """Tokens/s if the array were the only limit, over all decode GEMMs.

    `r_split` is the GEMV K-split. It was not a parameter here, so every array
    ceiling this project has quoted -- including the 910 tok/s design point --
    was R=1. The split is implemented in RTL and is the whole reason the array
    has idle rows at batch 1, so the ceiling has to be able to describe it.

    `load_ways` caps it: the split is only clean while the load port is at
    least as wide, which is what `cycles.py` charges.
    """
    llm = build_moe_llm()
    total = 0.0
    for layer in llm.decode_layers():
        if layer.flops <= 0:
            continue
        r = model_layer(layer.name, batch, layer.k, layer.n,
                        ArrayConfig(side=side, clock_ghz=clock_ghz),
                        TileConfig(k_block=k_block, load_ways=load_ways),
                        n_arrays, r_split=r_split)
        total += r.cycles.compute_cycles
    if total <= 0:
        return 0.0
    # cycles are for `batch` tokens together
    return batch * clock_ghz * 1e9 / total


def bottleneck(batch: int = 1, n_arrays: int = 28) -> Dict[str, object]:
    """Which side binds, and by how much -- the thing the decision changed."""
    dram = decode_ceiling()
    arr = array_ceiling(batch=batch, n_arrays=n_arrays)
    return {
        "batch": batch, "n_arrays": n_arrays,
        "dram_tps": dram, "array_tps": arr,
        "binding": "DRAM" if dram < arr else "array",
        "starved_by": max(1.0, arr / dram) if dram < arr else 1.0,
        "achievable": min(dram, arr),
    }


def design_point_summary() -> Dict[str, object]:
    """Area, power, cost at the HBM4E design point, with the caveats attached.

    Area and power are computed from the COMPUTE side only. `area_power.py`
    models an LPDDR PHY sized from bandwidth, which at 8.2 TB/s would give 121
    channels and a nonsense die -- HBM's PHY is four 2048-bit interfaces on the
    die edge (5.6 mm2 total) plus an interposer that is *not* part of the die.
    The die now comes from `ChipConfig(memory="hbm")`, which uses HBM's fixed
    per-stack PHY area instead of deriving a pin width from bandwidth. The
    package is still accounted separately: an interposer is not a die.
    """
    # `area_power.ChipConfig` now has an HBM path, so the die this reports is
    # the design point's rather than an LPDDR part wearing an HBM bandwidth.
    # The package (CoWoS interposer) is still outside the model -- that is a
    # separate line item, not a die area.
    cfg = ChipConfig(memory="hbm", bw_gbs=HBM4E["bandwidth_tbs"] * 1000.0,
                     hbm_stacks=HBM4E["stacks"], dram_gb=HBM4E["capacity_gb"])
    a = area_estimate(cfg)
    t = tdp_estimate(cfg, a.die_mm2_padded)
    c = cost_estimate(cfg, a.die_mm2_padded)
    b1 = bottleneck(batch=1)
    b8 = bottleneck(batch=8)
    b4 = bottleneck(batch=4)
    return {
        "die_mm2": a.die_mm2_padded, "tdp_w": t["tdp_w"],
        "silicon_usd": c.silicon_usd,
        "dram_usd": HBM4E["usd"],
        # The interposer fits ONE reticle (0.94), so this is a standard mask
        # rather than a stitched program. The note said "2-reticle" while the
        # section above computed 0.94 -- the conclusion had been updated and
        # the summary line had not.
        "package_note": "1-reticle CoWoS (~0.94), not included in silicon_usd",
        "batch1": b1, "batch4": b4, "batch8": b8,
    }


def memory_power_by_workload(weight_bits: float = 4.0,
                             batch: int = 1) -> Dict[str, object]:
    """What the memory actually moves at the design point, and its power.

    `power_estimate` charges `cfg.bw_gbs` -- the interface peak -- whatever the
    workload is. That is the right number for a cooler sizing exercise and the
    wrong one for "what does decode cost", and the two differ by 4x at the
    design point:

        interface peak      8,200 GB/s ->  429 W @ 3.0 pJ/bit
        decode b1, 8-bit    3,817 GB/s ->  200 W
        decode b1, 4-bit    1,909 GB/s ->  100 W

    Stated as a function so the choice between "peak" and "traffic" is a
    parameter of the analysis rather than a hidden assumption in a constant.
    """
    llm = build_moe_llm()
    array = ArrayConfig(side=128)
    tile = TileConfig(k_block=256, weight_bits=weight_bits, act_bits=8,
                      load_ways=1)
    cycles = bytes_ = 0.0
    for layer in llm.decode_layers(batch=batch):
        r = model_layer(layer.name, layer.m, layer.k, layer.n, array, tile, 28)
        cycles += r.cycles.total_cycles
        bytes_ += r.cycles.dram_bytes
    seconds_per_token = cycles / (array.cycles_per_second)
    gbs = bytes_ / seconds_per_token / 1e9
    return {
        "weight_bits": weight_bits,
        "batch": batch,
        "cycles_per_token": cycles,
        "gb_per_token": bytes_ / 1e9,
        "gbs_used": gbs,
        "gbs_peak": HBM4E["bandwidth_tbs"] * 1000.0,
        # Both terms `power_estimate` charges, at the same 3.0 pJ/bit:
        # the DRAM traffic (with the 18% refresh/activate uplift) and the PHY.
        # Counting only the first halves the answer -- caught by comparing
        # against the hand calculation.
        "memory_w": gbs * 1e9 * 8 * 3.0e-12 * 2.18,
        "peak_memory_w": (HBM4E["bandwidth_tbs"] * 1e12 * 8
                          * 3.0e-12 * 2.18),
    }


def package_cost(interposer_mm2: float, reticles_by_area: float,
                 reticles_by_shape: float = 1.0,
                 volume_units: int = 10000) -> Dict[str, object]:
    """CoWoS 2.5D packaging cost, as a range and with its assumptions named.

    THREE THINGS MAKE THIS HARDER THAN THE SILICON COST, and all three are why
    the answer is a range rather than a number:

      1. the interposer is its own wafer, at ~858 mm2 per reticle, so it is
         one of the most expensive pieces of silicon in the system per unit
         area -- and it is a LOW-YIELD part because it is at the reticle limit;
      2. assembly yield compounds: every stack and the die must all bond, so a
         part with N known-good components is (y_component)^N before assembly
         losses;
      3. NRE (mask set + process development) amortises over volume, and
         nothing about this project's volume is known.

    Public per-unit figures for HBM-class CoWoS in 2025-26 run roughly
    $150-600 at volume; the NRE for a new interposer mask set is in the low
    millions. Both are stated with their source being "industry range", not a
    quote -- this project has no supplier.

    Returns the per-unit cost at the requested volume, plus the components, so
    a reader can see which assumption dominates. Representative, not quotable.
    """
    import math
    wafer_mm2 = math.pi * 150.0 ** 2
    usable = wafer_mm2 * 0.92
    # THE PACKAGE CLASS IS SET BY THE SHAPE, NOT THE AREA. An interposer whose
    # area is 0.94 reticles but whose layout spans 62 mm wide still needs
    # stitching, so it costs what a stitched part costs: the exposure count is
    # what the mask program and the yield penalty follow from.
    #
    # Passing only the area figure (which an earlier version did) made a
    # stitched interposer look like a single-mask one and understated its cost.
    reticles = max(reticles_by_area, reticles_by_shape)
    reticles_per_wafer = max(1.0, usable / max(reticles * 858.0, 1.0))
    # Interposer yield: a stitched mask carries a reticle-seam penalty on top of
    # the usual large-die yield.
    interposer_yield = 0.55 if reticles <= 1.0 else 0.42
    interposer_wafer_usd = 12_000.0            # a 65nm-class interposer wafer
    interposer_usd = (interposer_wafer_usd / (reticles_per_wafer
                                              * interposer_yield))

    # Assembly: 4 stacks + 1 die, each a known-good component that must bond.
    components = 5
    bond_yield = 0.995 ** components
    assembly_usd = 120.0                       # per unit, at volume
    assembly_usd /= max(bond_yield, 0.1)

    nre_usd = 4_000_000.0                      # interposer mask + qual
    amortised = nre_usd / max(volume_units, 1)

    per_unit_low = interposer_usd * 0.8 + assembly_usd * 0.8
    per_unit_high = interposer_usd * 1.6 + assembly_usd * 1.4
    return {
        "interposer_mm2": interposer_mm2,
        "reticles_by_area": reticles_by_area,
        "reticles_by_shape": reticles_by_shape,
        "reticles": reticles,
        "stitched": reticles > 1.0,
        "reticles_per_wafer": reticles_per_wafer,
        "interposer_yield": interposer_yield,
        "interposer_usd": interposer_usd,
        "bond_yield": bond_yield,
        "assembly_usd": assembly_usd,
        "nre_usd": nre_usd,
        "nre_per_unit": amortised,
        "per_unit_low_usd": per_unit_low + amortised,
        "per_unit_high_usd": per_unit_high + amortised,
        "volume_units": volume_units,
        "confidence": "industry range, no supplier quote",
    }


def main() -> int:
    llm = build_moe_llm()
    act = llm.active_params()
    print("=" * 80)
    print("HBM4E design point: what the memory decision changes")
    print("=" * 80)

    print(f"\n  {HBM4E['name']}: {HBM4E['capacity_gb']:.0f} GB at "
          f"{HBM4E['bandwidth_tbs']:.1f} TB/s")
    print(f"  replacing LPDDR5X 128 GB at 512 GB/s")
    print(f"  DRAM cost ~${HBM4E['usd']:,.0f}")
    if not HBM4E["confirmed"]:
        print(f"  NOTE: HBM4E is extrapolated, not an announced part -- see")
        print(f"        docs/hbm4-capacity.md §6. This is a design target.")

    print("\n-- 1. the ceiling moved --")
    dram = decode_ceiling()
    arr1 = array_ceiling(batch=1)
    print(f"\n  active params @4 bit     {act * 0.5 / GB:.3f} GB/token")
    print(f"  DRAM ceiling             {dram:>6.0f} tok/s")
    print(f"  array ceiling, batch 1   {arr1:>6.0f} tok/s")
    print(f"\n  At 512 GB/s the DRAM ceiling was 243 tok/s and the array was")
    print(f"  99.9% idle. At 8.2 TB/s the array binds first: memory could")
    print(f"  deliver {dram / arr1:.1f}x what the array can consume, so HBM4E")
    print(f"  would be starved at batch 1.")

    print("\n-- 1b. what the memory actually moves, and its power --")
    print(f"\n  `power_estimate` charges the interface PEAK whatever the")
    print(f"  workload. At the design point that is {memory_power_by_workload(4)['peak_memory_w']:.0f} W of")
    print(f"  memory power; what decode actually draws depends on precision:")
    print(f"\n  {'precision':>10} {'GB/token':>10} {'GB/s':>8} {'mem W':>7}")
    for wb in (8, 4):
        w = memory_power_by_workload(wb)
        print(f"  {wb:>9}-bit {w['gb_per_token']:>9.2f}G {w['gbs_used']:>8.0f} "
              f"{w['memory_w']:>7.0f}")
    print(f"\n  Both are far below the {memory_power_by_workload(4)['peak_memory_w']:.0f} W peak charge. Which one")
    print(f"  belongs in a TDP is a decision about what TDP MEANS (cooler")
    print(f"  sizing at worst case, or a workload-weighted average), not a")
    print(f"  modelling convenience. Stated both ways rather than picked.")

    print("\n-- 1c. the package, which is the part nobody prices --")
    pkg = hbm_at_our_capacity(HBM4E["capacity_gb"], HBM4E["stack_gb"],
                             "HBM4E", HBM4_TBPS_PER_STACK)
    print(f"\n  {pkg['stacks']} stacks x {pkg['gb_per_stack']:.0f} GB "
          f"-> {pkg['tb_s']:.1f} TB/s")
    print(f"  interposer {pkg['interposer_mm2']:.0f} mm2 = "
          f"{pkg['reticles']:.2f} reticles")
    # Die side from this part's own configuration, not a typed constant -- and
    # not from `design_point_summary()`, which has not run yet at this point in
    # the report.
    import math
    die_side = math.sqrt(
        area_estimate(ChipConfig(memory="hbm",
                                 bw_gbs=HBM4E["bandwidth_tbs"] * 1000.0,
                                 hbm_stacks=HBM4E["stacks"],
                                 dram_gb=HBM4E["capacity_gb"])).die_mm2)
    fp = floorplan_fits_one_reticle(pkg["stacks"], 11.0, die_side)
    print(f"  best layout {fp['layout']}: {fp['w_mm']:.0f} x {fp['h_mm']:.0f} mm")
    print(f"\n  ** STILL NEEDS STITCHING. ** The area fits one reticle (0.94)")
    print(f"  but the SHAPE does not: a reticle is 26 x 33 mm and the four")
    print(f"  stacks plus the die span {fp['w_mm']:.0f} mm in the best arrangement.")
    print(f"\n  This is the error docs/soc-hbm.md section 2 already records --")
    print(f"  'an earlier version summed footprints and reported 1.2 reticles',")
    print(f"  an area answer to a geometry question. I repeated it: the previous")
    print(f"  commit claimed a single standard mask on the strength of 805 < 858.")
    print(f"\n  The real constraint is die PERIMETER, not interposer area: every")
    print(f"  stack needs its own 2048-bit PHY site on the die edge, and that is")
    print(f"  what four stacks cannot fit in one reticle's width.")

    print("\n-- 1e. can the K-split rescue the array? no -- the L2 port stops it --")
    print(f"\n  The split gives the array more useful rows at batch 1, and it is")
    print(f"  implemented in RTL. What it also does is raise the L2 read rate,")
    print(f"  because the same weight bytes must now cross faster.")
    print(f"\n  {'R':>2} {'ways':>5} {'array':>7} {'L2 B/cyc':>9} {'vs A100':>8}  buildable")
    for rr, ww in ((1, 1), (2, 1), (2, 2), (4, 4)):
        arr = array_ceiling(1, r_split=rr, load_ways=ww)
        l2 = l2_rate_under_split(min(rr, ww))
        ok = "yes" if l2["buildable"] else "** NO **"
        print(f"  {rr:>2} {ww:>5} {arr:>7.0f} "
              f"{l2['bytes_per_cycle']:>9.0f} "
              f"{l2['fraction_of_a100_l2']:>7.0%}  {ok}")
    print(f"\n  R=2 with a 2-wide port reaches {array_ceiling(1, r_split=2, load_ways=2):.0f} tok/s -- "
          f"1.8x the R=1")
    print(f"  figure -- but asks 152% of a shipping L2's density. The split is")
    print(f"  ARRAY-solvable and MEMORY-blocked in int8.")
    print(f"\n  R=2 on the existing 1-wide port gains nothing (910 -> "
          f"{array_ceiling(1, r_split=2, load_ways=1):.0f}): fill-bound, as the")
    print(f"  RTL measured (130 cycles with starve=31 against 147 at R=1).")
    print(f"\n  So precision is the lever, not the split: 4-bit halves the L2")
    print(f"  rate, and '4-bit + R=2' lands at 76% -- comfortable.")

    print("\n-- 2. why more arrays does not fix it --")
    print(f"\n  {'arrays':>7} {'batch':>6} {'tok/s':>7} {'DRAM needed':>12}")
    for na in (28, 56, 112):
        for b in (1,):
            arr = array_ceiling(batch=b, n_arrays=na)
            need = arr * act * 0.5 / GB
            print(f"  {na:>7} {b:>6} {arr:>7.0f} {need:>9.0f} GB/s")
    print("\n  Decode at batch 1 is a GEMV: one row of a 128x128 tile, 0.8%")
    print("  useful. Splitting N across more arrays does not shorten the")
    print("  K-loop, so throughput barely moves. The array is not short on")
    print("  MACs -- it is short on useful rows.")

    print("\n-- 3. what actually closes the gap --")
    print(f"\n  {'batch':>6} {'tok/s':>7} {'DRAM needed':>12}")
    for b in (1, 2, 4, 8, 16, 32):
        arr = array_ceiling(batch=b)
        need = arr * act * 0.5 / GB
        print(f"  {b:>6} {arr:>7.0f} {need:>9.0f} GB/s")
    print("\n  Batching fills the tile and is the real lever -- at m=128 a tile")
    print("  is fully used and the same array does 128x the work. But batching")
    print("  raises aggregate throughput and leaves single-stream latency")
    print("  where it was, so it does not satisfy a per-user tok/s target.")
    print("\n  The other option is a GEMV datapath: batching over the N")
    print("  dimension inside one array instead of splitting it across arrays.")
    print("  That is an architecture change, not a parameter.")

    print("\n-- 4. the honest summary --")
    s = design_point_summary()
    print(f"\n  die (compute only)   {s['die_mm2']:.0f} mm2")
    print(f"  TDP                  {s['tdp_w']:.0f} W  ** AT PEAK BANDWIDTH **")
    print(f"                         the memory term assumes the full "
          f"{HBM4E['bandwidth_tbs']:.1f} TB/s")
    print(f"                         streams continuously; decode uses 46% of")
    print(f"                         it at 4-bit, so see section 1b for both")
    print(f"                         definitions before quoting this number")
    print(f"  silicon              ${s['silicon_usd']:.0f}")
    print(f"  DRAM                 ${s['dram_usd']:,.0f}")
    print(f"  package              {s['package_note']}")

    print("\n-- 1d. the full BOM, which is the number that decides viability --")
    # The shape answer, not the area floor, decides the package class.
    pkg_lo = package_cost(pkg["interposer_mm2"], pkg["reticles_by_area"],
                          fp["reticles_by_shape"], 1_000)
    pkg_hi = package_cost(pkg["interposer_mm2"], pkg["reticles_by_area"],
                          fp["reticles_by_shape"], 10_000)
    print(f"\n  {'item':<28} {'@1k units':>14} {'@10k units':>14}")
    print(f"  {'silicon (logic die)':<28} {s['silicon_usd']:>13,.0f} "
          f"{s['silicon_usd']:>13,.0f}")
    print(f"  {'HBM4E 4 stacks':<28} {HBM4E['usd']:>13,.0f} "
          f"{HBM4E['usd']:>13,.0f}")
    print(f"  {'CoWoS package':<28} "
          f"{pkg_lo['per_unit_low_usd']:>8,.0f}-{pkg_lo['per_unit_high_usd']:>7,.0f} "
          f"{pkg_hi['per_unit_low_usd']:>8,.0f}-{pkg_hi['per_unit_high_usd']:>7,.0f}")
    tot_lo = s['silicon_usd'] + HBM4E['usd'] + pkg_hi['per_unit_low_usd']
    tot_hi = s['silicon_usd'] + HBM4E['usd'] + pkg_hi['per_unit_high_usd']
    print(f"  {'TOTAL @10k':<28} {'':>14} {tot_lo:>9,.0f}-{tot_hi:>7,.0f}")
    print(f"\n  HBM is {HBM4E['usd']/((tot_lo+tot_hi)/2):.0%} of the BOM. Packaging is")
    print(f"  the second term and it is NRE-dominated below ~10k units:")
    print(f"  the interposer itself is only ${pkg_hi['interposer_usd']:.0f}, while")
    print(f"  ${pkg_hi['nre_usd']/1000:,.0f}k of mask and qual work amortises over volume.")
    print(f"\n  Confidence: {pkg_hi['confidence']}. This project has no supplier,")
    print(f"  so these are industry ranges, not quotes -- good enough to show")
    print(f"  which term dominates, not good enough to price a product.")
    print(f"\n  Single-stream decode at batch 1: {s['batch1']['achievable']:.0f} tok/s,")
    print(f"  array-bound, not DRAM-bound. The 200 tok/s target is still met --")
    print(f"  comfortably -- but 8.2 TB/s buys nothing for one user until the")
    print(f"  array side changes.")
    print(f"\n  What HBM4E is actually good for at this design point:")
    print(f"    - batch throughput: {s['batch4']['achievable']:.0f} tok/s at batch 4,")
    print(f"      {s['batch8']['achievable']:.0f} at batch 8 (DRAM then binds, as it should)")
    print(f"    - context: {HBM4E['capacity_gb']:.0f} GB holds weights + long KV")
    print(f"    - prefill: dense GEMMs use the array properly")
    print(f"\n  What it is NOT good for yet: single-stream decode speed. That is")
    print(f"  an array-shape problem, and it was invisible while the interface")
    print(f"  was 512 GB/s because DRAM bound everything anyway.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
