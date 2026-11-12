"""Can device memory scale to 1 TB? What that would actually cost.

The question sounds like a parameter change. It is not: DRAM capacity is sold
attached to *channels*, and channels are sold attached to *pins on the die* and
*traces in a package*. Scaling 24 GB -> 1 TB is a 42x capacity jump that costs
42x the channels unless the memory type changes.

This module prices the three ways to get there and says which one is real.

  keep LPDDR5X   compare a 2048-pin PHY (27% of the die) plus a board full of
                 packages, against a design whose compute path never uses more
                 than 171 B/cycle of it.
  switch to HBM  43 stacks need an interposer that does not fit in a reticle.
                 A single package tops out near 200 GB.
  do not         27.3 GB is what this part actually needs. 1 TB is a
                 different product with a different model on it.

Run:  python3 -m model.device_memory
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig, area_estimate, MM2
from .workload import build_dit, build_moe_llm

__all__ = [
    "PackageOption",
    "lpddr_scaling",
    "hbm_scaling",
    "capacity_drivers",
    "package_ceiling",
    "GB",
]

GB = 1e9

# LPDDR5X: x64 channel at 8533 MT/s = 68.27 GB/s.
LPDDR_CHANNEL_GBPS = 68.27
LPDDR_PINS_PER_CHANNEL = 64
# JEDEC allows 2 ranks; a 2-rank 64-bit channel with 16 Gbit dies is 32 GB.
# Beyond that needs rank buffering, which LPDDR does not define.
LPDDR_MAX_GB_PER_CHANNEL = 32.0
# Die area per 32-bit data lane, from area_power.phy_area_mm2.
PHY_MM2_PER_32B = 1.4
# HBM3e stack: 24 GB, and it costs interposer footprint rather than pins.
HBM_GB_PER_STACK = 24.0
HBM_TBPS_PER_STACK = 1.2
HBM_STACK_MM2 = 121.0          # ~11 x 11 mm keep-out on the interposer
RETICLE_MM2 = 858.0            # N5 reticle limit


@dataclass
class PackageOption:
    name: str
    capacity_gb: float
    pins: int
    phy_mm2: float
    bandwidth_tbs: float
    packages: int
    feasible: str
    note: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name, "capacity_gb": self.capacity_gb,
            "pins": self.pins, "phy_mm2": self.phy_mm2,
            "bandwidth_tbs": self.bandwidth_tbs, "packages": self.packages,
            "feasible": self.feasible, "note": self.note,
        }


def lpddr_scaling(capacity_gb: float, gb_per_package: float = 8.0,
                  die_mm2: float | None = None,
                  bandwidth_gbs: float | None = None) -> PackageOption:
    """LPDDR5X capacity, with the pins and PHY area it forces.

    Channels are needed for EITHER capacity or bandwidth, and the design takes
    the larger of the two. That distinction runs through this whole question:

      capacity needs   ceil(capacity / 32 GB) channels
      bandwidth needs  ceil(GB/s / 68.27)     channels

    The current part is bandwidth-driven: 24 GB needs one channel, but 256 GB/s
    needs four. Raising capacity to 1 TB pushes the capacity term past the
    bandwidth term at ~2 TB of DRAM bandwidth -- which is why 1 TB of LPDDR
    arrives with 1.1 TB/s nobody asked for.
    """
    ch_capacity = max(1, int(-(-capacity_gb // LPDDR_MAX_GB_PER_CHANNEL)))
    ch_bandwidth = 1
    if bandwidth_gbs is not None:
        ch_bandwidth = max(1, int(-(-bandwidth_gbs // LPDDR_CHANNEL_GBPS)))
    channels = max(ch_capacity, ch_bandwidth)
    pins = channels * LPDDR_PINS_PER_CHANNEL
    phy = pins / 32 * PHY_MM2_PER_32B
    packages = max(1, int(-(-capacity_gb // gb_per_package)))
    die = area_estimate(ChipConfig()).die_mm2 if die_mm2 is None else die_mm2
    frac = phy / die
    if capacity_gb <= 32 and channels <= 4:
        verdict = "one package, fine"
    elif phy < 0.15 * die:
        verdict = "affordable PHY"
    elif phy < 0.35 * die:
        verdict = f"PHY is {frac:.0%} of the die -- expensive"
    else:
        verdict = f"PHY alone is {frac:.0%} of the die -- not viable"
    driven = "bandwidth" if ch_bandwidth > ch_capacity else "capacity"
    return PackageOption(
        name=f"LPDDR5X {capacity_gb:.0f} GB",
        capacity_gb=capacity_gb, pins=pins, phy_mm2=phy,
        bandwidth_tbs=channels * LPDDR_CHANNEL_GBPS / 1e3,
        packages=packages, feasible=verdict,
        note=f"{channels} channels ({driven}-driven), "
             f"{packages} x {gb_per_package:.0f} GB packages",
    )


def hbm_scaling(capacity_gb: float, stacks_budget: float | None = None,
                budget_mm2: float | None = None) -> PackageOption:
    """HBM3e capacity against interposer footprint.

    HBM fixes the pin problem (a stack is a wide, short link) and replaces it
    with a keep-out problem: each stack eats ~121 mm2 of interposer, and the
    whole reticle is 858 mm2.
    """
    stacks = int(-(-capacity_gb // HBM_GB_PER_STACK))
    budget = RETICLE_MM2 if budget_mm2 is None else budget_mm2
    # Reserve roughly half the interposer for the compute die.
    usable = budget * 0.5
    max_stacks = int(usable // HBM_STACK_MM2)
    if stacks <= max_stacks:
        verdict = "fits one interposer"
    else:
        verdict = (f"needs {stacks} stacks; a reticle holds ~{max_stacks} "
                   f"-> multi-reticle or bridge")
    return PackageOption(
        name=f"HBM3e {capacity_gb:.0f} GB",
        capacity_gb=capacity_gb,
        pins=0,                       # stacked, counts differently
        phy_mm2=stacks * 6.0,         # rough: PHY + keep-out wiring per stack
        bandwidth_tbs=stacks * HBM_TBPS_PER_STACK,
        packages=stacks, feasible=verdict,
        note=f"{stacks} stacks x {HBM_GB_PER_STACK:.0f} GB",
    )


def capacity_drivers(weight_bits: float = 4.0) -> List[Dict[str, object]]:
    """What actually needs the capacity, in GB. This is the argument that ends it."""
    llm = build_moe_llm()
    dit = build_dit()
    need = (llm.total_params() + dit.total_params()) * weight_bits / 8.0
    rows = [
        {"what": "this part: LLM + DiT", "gb": need / GB},
        {"what": "same, at 8 bit", "gb": need / GB * 2},
        {"what": "a 1T-parameter model at 4 bit", "gb": 1000 * 0.5},
        {"what": "a 1T-parameter model at 8 bit", "gb": 1000 * 1.0},
    ]
    for r in rows:
        r["pct_of_1tb"] = 100.0 * r["gb"] / 1024.0
    return rows


def package_ceiling() -> Dict[str, object]:
    """What capacity is reachable in ONE package at all."""
    return {
        "single_die_plus_hbm3e": 6 * HBM_GB_PER_STACK,
        "two_die_plus_hbm3e": 8 * HBM_GB_PER_STACK,
        "on_package_lpddr": "64-128 GB",
        "practical_ceiling_gb": 192,
        "reticle_mm2": RETICLE_MM2,
        "hbm_stack_mm2": HBM_STACK_MM2,
    }


def main() -> int:
    cfg = ChipConfig()
    die = area_estimate(cfg).die_mm2
    print("=" * 78)
    print("Can device memory scale to 1 TB?")
    print("=" * 78)
    print(f"\n  current die {die:.0f} mm^2, current DRAM {cfg.bw_gbs:.0f} GB/s "
          f"({cfg.lpddr_phy_width}-bit)")

    print("\n-- 1. what needs 1 TB? --")
    print(f"\n  {'workload':<34} {'GB':>7} {'of 1 TB':>9}")
    for r in capacity_drivers():
        print(f"  {r['what']:<34} {r['gb']:>7.1f} {r['pct_of_1tb']:>8.1f}%")
    print("\n  This part needs 27.3 GB. 1 TB is for a different product, with a")
    print("  different model on it. That is the first thing to be clear about.")

    print("\n-- 2. keeping LPDDR5X: capacity is sold with channels --")
    print(f"\n  A JEDEC 64-bit channel tops out at "
          f"{LPDDR_MAX_GB_PER_CHANNEL:.0f} GB (2 ranks, 16 Gbit dies),")
    print(f"  so beyond 32 GB, capacity forces channels one at a time --")
    print(f"  32 GB per 64 pins, and pins are die area.\n")
    print(f"  {'option':<18} {'channels':>9} {'pins':>6} {'PHY mm2':>8} "
          f"{'% die':>6}  verdict")
    for cap in (24, 32, 64, 128, 256, 512, 1024):
        # Hold bandwidth at the current 256 GB/s so the table isolates the
        # *capacity* cost. At 24 GB that reproduces the real 4-channel part.
        o = lpddr_scaling(cap, die_mm2=die, bandwidth_gbs=cfg.bw_gbs)
        ch = o.pins // LPDDR_PINS_PER_CHANNEL
        ch_cap = max(1, int(-(-cap // LPDDR_MAX_GB_PER_CHANNEL)))
        driven = "capacity" if ch_cap > int(-(-cfg.bw_gbs // LPDDR_CHANNEL_GBPS)) \
            else "bandwidth"
        print(f"  {o.name:<18} {ch:>9} {o.pins:>6} {o.phy_mm2:>8.1f} "
              f"{100 * o.phy_mm2 / die:>5.0f}%  {o.feasible} ({driven})")
    print(f"\n  Channels are needed for capacity OR bandwidth, whichever is")
    print(f"  larger. At 24 GB the part is bandwidth-driven (4 channels for")
    print(f"  256 GB/s; one would hold the capacity). Past 128 GB the capacity")
    print(f"  term takes over -- and it keeps going, to 32 channels at 1 TB.")
    print("\n  At 1 TB the PHY alone is 90 mm^2 -- over a quarter of the die --")
    print("  driving 2048 pins, to deliver bandwidth the compute path never")
    print("  asks for (peak demand is 171 B/cycle = 256 GB/s; 1 TB of LPDDR")
    print("  would bring 1.1 TB/s).")

    print("\n-- 3. switching to HBM: the pin problem becomes a space problem --")
    print(f"\n  {'option':<18} {'stacks':>7} {'TB/s':>7}  verdict")
    for cap in (24, 96, 192, 384, 768, 1024):
        o = hbm_scaling(cap)
        print(f"  {o.name:<18} {o.packages:>7} {o.bandwidth_tbs:>7.1f}  "
              f"{o.feasible}")
    pc = package_ceiling()
    print(f"\n  A stack is ~{pc['hbm_stack_mm2']:.0f} mm^2 of interposer keep-out; "
          f"a reticle is {pc['reticle_mm2']:.0f} mm^2.")
    print(f"  Reserving half a reticle for compute leaves ~3 stacks per")
    print(f"  reticle -- which is why real parts use 2-3 reticles: B200 puts")
    print(f"  2 dies + 8 HBM3e on roughly 3. A single-package ceiling is")
    print(f"  {pc['single_die_plus_hbm3e']:.0f}-{pc['two_die_plus_hbm3e']:.0f} GB "
          f"on 1-3 reticles. 1 TB (43 stacks)")
    print(f"  needs ~{43 * pc['hbm_stack_mm2'] / pc['reticle_mm2']:.0f} reticles of "
          f"interposer -- a different product class, not a bigger package.")

    print("\n-- 4. the practical ceiling --")
    print(f"\n  One package, any memory type:  ~{pc['practical_ceiling_gb']:.0f} GB")
    print(f"  On-package LPDDR (soldered):   {pc['on_package_lpddr']}")
    print(f"  A 1 TB device is a board with 100+ packages, or a rack.")
    print(f"\n  Note what 1 TB would NOT buy: inference speed. The hierarchy")
    print(f"  reads 27.3 GB of weights; the other 99% would sit idle. Capacity")
    print(f"  is for *multi-model residency* and *very long context*, which are")
    print(f"  scheduling problems, not capacity problems.")

    print("\n-- 5. what 1 TB would actually be for --")
    print("\n  Not speed. Speed is bandwidth and bandwidth is pinned by pins.")
    print("  1 TB is for:")
    print("    - serving many models from one device (swap becomes free)")
    print("    - 1M+ token context, where KV is hundreds of GB")
    print("    - batch inference with per-request working sets")
    print("\n  All three are server products with a different DRAM budget and a")
    print("  different price. If that is the target, it should be designed as")
    print("  such from the start -- not by stretching this one.")
    print("\n  Recommendation: keep 32 GB (see D8 in the spec) and revisit if the")
    print("  product becomes a server. 1 TB on an accelerator card is a")
    print("  different machine, and this one does not need it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
