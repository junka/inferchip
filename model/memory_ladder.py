"""Is anything faster than HBM? The memory technology ladder, 2026.

The question has three different answers depending on which "faster" is meant,
and confusing them is how memory decisions go wrong:

  bandwidth  HBM4 gives 2 TB/s per stack against HBM3e's 1.2 -- a 1.7x step,
             not a change of regime.
  latency    nothing off-package beats HBM. On-die SRAM is ~100x faster to
             first word, but it cannot hold a model.
  capacity    nothing beats HBM3e/HBM4 per unit of package area. This is the
             axis HBM actually wins, and it is why it exists.

The honest shape of the answer:

  1. HBM4 is the next step and it is a real one, but 1.7x bandwidth for
     roughly 1.2x cost -- it does not change what the design can do.
  2. GDDR7 gives more bandwidth per dollar than LPDDR5X and far less than
     HBM, at the cost of many more packages.
  3. On-die SRAM is ~4 TB/s/mm2 and ~0.004 GB/mm2, so a model does not fit.
     It is the level *above* HBM in the hierarchy, not a replacement.
  4. There is no announced technology in 2026 that is both faster than HBM4
     and able to hold 128 GB.

So: HBM4 is the ceiling for this design, not a stepping stone to something
dramatically better. The next real jump is 3D-stacked DRAM on logic or optical
interconnect, and neither ships.

Run:  python3 -m model.memory_ladder
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

__all__ = [
    "Tech",
    "LADDER",
    "at_capacity",
    "next_step",
    "GB",
]

GB = 1e9

# Bytes/s the design needs for 200 tok/s single-stream decode.
REQUIRED_BW_BPS = 512e9


@dataclass
class Tech:
    name: str
    gb_per_device: float
    gbps_per_device: float          # GB/s, one device or channel
    pins_per_device: int
    pj_per_bit: float
    usd_per_gb: float
    package: str
    status: str
    # Bytes/cycle/mm2 for on-die memory; 0 for anything off-package.
    on_die: bool = False

    @property
    def tb_s_per_device(self) -> float:
        return self.gbps_per_device / 1e3


LADDER: List[Tech] = [
    Tech("on-die SRAM (L2-class)", 0.004, 195_000.0, 0, 0.05, 1000.0,
         "within the die", "shipping", on_die=True),
    Tech("HBM4 16-high", 48.0, 2048.0, 2048, 3.0, 90.0,
         "2.5D interposer", "2027"),
    Tech("HBM4", 36.0, 2048.0, 2048, 3.0, 85.0,
         "2.5D interposer", "2026-27"),
    Tech("HBM3e", 24.0, 1200.0, 1024, 3.5, 70.0,
         "2.5D interposer", "shipping"),
    Tech("GDDR7", 3.0, 128.0, 32, 6.0, 9.0,
         "board, many packages", "shipping"),
    Tech("LPDDR5X", 32.0, 68.0, 64, 5.0, 4.0,
         "standard BGA", "shipping"),
]


def at_capacity(capacity_gb: float = 128.0,
                required_bps: float = REQUIRED_BW_BPS) -> List[Dict[str, object]]:
    """Every technology sized to hold `capacity_gb`, with its bandwidth cost.

    Works for on-die SRAM too, where the "devices" figure becomes the number of
    dies' worth of area -- which is the point: 128 GB of SRAM needs tens of
    reticles and is not a memory choice at all.
    """
    rows = []
    for t in LADDER:
        # On-die memory is not bought per device or per GB -- it is bought as
        # silicon area. Quoting devices, $/GB or TB/s for it produces
        # meaningless figures (scaling L2 density across 32,000 mm2 gives a
        # nonsensical 6,240 TB/s), so report reticle count and nothing else.
        if t.on_die:
            mm2 = capacity_gb / t.gb_per_device
            devices = None
            tbs = None
            usd = None
            reticles = mm2 / 858.0
        else:
            # Devices must be whole AND round UP: 5.33 stacks does not hold
            # 128 GB. Float division here silently reported 5 HBM3e stacks.
            devices = math.ceil(capacity_gb / t.gb_per_device)
            tbs = devices * t.tb_s_per_device
            usd = capacity_gb * t.usd_per_gb
            reticles = None
        # Energy to sustain the required rate (bytes -> bits).
        pj = required_bps * 8 * t.pj_per_bit * 1e-12
        rows.append({
            "name": t.name,
            "devices": devices,
            "tb_s": tbs,
            "tb_s_per_device": t.tb_s_per_device,
            "energy_w_at_target": pj,
            "usd": usd,
            "reticles": reticles,
            "package": t.package,
            "status": t.status,
            "on_die": t.on_die,
            "holds_capacity": not t.on_die,
        })
    return rows


def next_step() -> Dict[str, object]:
    """HBM3e -> HBM4: how much of a step is it, really?"""
    hbm3e = next(t for t in LADDER if t.name == "HBM3e")
    hbm4 = next(t for t in LADDER if t.name == "HBM4")
    return {
        "bandwidth_gain": hbm4.gbps_per_device / hbm3e.gbps_per_device,
        "capacity_gain": hbm4.gb_per_device / hbm3e.gb_per_device,
        "energy_gain": hbm3e.pj_per_bit / hbm4.pj_per_bit,
        "cost_gain": hbm4.usd_per_gb / hbm3e.usd_per_gb,
        "stacks_for_128gb": 128.0 / hbm4.gb_per_device,
        "shipping": hbm4.status,
    }


def main() -> int:
    print("=" * 80)
    print("Is anything faster than HBM? The 2026 memory ladder")
    print("=" * 80)

    print("\n-- 1. three different meanings of 'faster' --")
    print("\n  BANDWIDTH  HBM4 is 1.67x HBM3e per stack (2.0 vs 1.2 TB/s). A real")
    print("             step, not a regime change.")
    print("  LATENCY    Nothing off-package beats HBM. On-die SRAM is ~100x")
    print("             faster to first word but cannot hold a model.")
    print("  CAPACITY   Nothing beats HBM per unit of package area. This is the")
    print("             axis HBM actually wins, and the reason it exists.")

    print("\n-- 2. every technology at 128 GB --")
    print(f"\n  {'tech':<24} {'devs':>7} {'TB/s':>7} {'W':>4} {'cost':>12}  package")
    for r in at_capacity():
        if r["on_die"]:
            devs, tbs, watt = "--", "--", "--"
            cost = f"{r['reticles']:.0f} reticles"
        else:
            devs = str(r["devices"])
            tbs = f"{r['tb_s']:.1f}"
            watt = f"{r['energy_w_at_target']:.0f}"
            cost = f"${r['usd']:,.0f}"
        print(f"  {r['name']:<24} {devs:>7} {tbs:>7} {watt:>4} {cost:>12}"
              f"  {r['package']}")
    print("\n  The on-die row is the important one: 128 GB of SRAM is ~32,000")
    print("  mm2 -- about 37 reticles. Its bandwidth is not quoted because")
    print("  scaling L2 density across that area gives a meaningless number,")
    print("  and its capacity is effectively zero at any sane die size.")
    print("  On-die memory is the level ABOVE HBM in the hierarchy, not a")
    print("  replacement for it.")

    print("\n-- 3. HBM3e -> HBM4 --")
    n = next_step()
    print(f"\n  bandwidth per stack   {n['bandwidth_gain']:.2f}x")
    print(f"  capacity per stack    {n['capacity_gain']:.2f}x")
    print(f"  energy per bit        {n['energy_gain']:.2f}x better")
    print(f"  cost per GB           {n['cost_gain']:.2f}x")
    print(f"  stacks for 128 GB     {n['stacks_for_128gb']:.0f} (was 6)")
    print(f"  shipping              {n['shipping']}")
    print(f"\n  So HBM4 at 128 GB would give ~8 TB/s -- matching B300's 8 TB/s --")
    print(f"  with 4 stacks instead of 6. That is a better package and a real")
    print(f"  performance step, but it is a 1.7x on one axis, not a new class")
    print(f"  of memory.")

    print("\n-- 4. what would actually be 'faster than HBM' --")
    print("\n  Three candidates, none shipping in 2026:")
    print("    HBM4E / HBM5      continued scaling on the same package model.")
    print("                      Roadmap, roughly 2028+.")
    print("    3D-stacked DRAM   DRAM directly on the logic die, TSV-bonded, no")
    print("      on logic         interposer. Writes are the hard part (thermal).")
    print("                      Research and early samples, not a product.")
    print("    Optical / CXL     moves data between packages, not within one.")
    print("      far memory        Solves capacity, not latency -- CXL memory is")
    print("                      slower than local HBM by 3-10x.")
    print("\n  None of them changes the answer for this design in the next")
    print("  product cycle.")

    print("\n-- 5. the answer --")
    print("\n  Nothing shipping in 2026 is faster than HBM4 while also holding")
    print("  128 GB. HBM4 is the ceiling for this design, and at 128 GB it is")
    print("  8 TB/s -- B300 parity on bandwidth, with 4 stacks.")
    print("\n  What HBM4 does NOT fix: compute. The 5.1x TOPS gap is untouched")
    print("  by any memory choice, and it binds on prefill and image")
    print("  generation once bandwidth stops binding.")
    print("\n  Practical note: HBM4 is 2026-27 and allocation will be tighter")
    print("  than HBM3e's. If the product needs to ship before 2027, HBM3e is")
    print("  the part to design against, and HBM4 is a drop-in later if the")
    print("  interposer is designed for it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
