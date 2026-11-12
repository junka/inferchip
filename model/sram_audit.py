"""The SRAM constraint audit: capacity, area, bandwidth, and shape.

The project has been asserting "SRAM is cheap, 5% of the die, not the area
problem". That claim was made from **capacity** alone. This module checks the
three other ways SRAM can bind, and reports each separately:

  1. **Capacity** -- does 64 MB L2 plus per-array buffers fit?
  2. **Area** -- bitcell area is cheap; small-macro periphery is not.
  3. **Bandwidth** -- bytes/cycle the array *demands*, against what banks can
     deliver. This is the one `area_power.py` never charged.
  4. **Shape** -- skew-by-address forces 768 banks of 2 Kbit each per array.
     Real macros like 16-512 Kbit and roughly square; 2 Kbit is far below the
     efficient floor, so periphery dominates the area.

Run:  python3 -m model.sram_audit
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .area_power import (MM2, N5, ChipConfig, area_estimate, power_estimate,
                         sram_area_mm2)

__all__ = [
    "LocalSramShape",
    "local_sram_shape",
    "bandwidth_demand",
    "area_three_ways",
    "audit",
    "DEFAULT_SIDE",
    "DEFAULT_K_BLOCK",
    "DEFAULT_N_BUF",
]

DEFAULT_SIDE = 128
DEFAULT_K_BLOCK = 256
DEFAULT_N_BUF = 3

# Energy per bit accessed in a local (array-adjacent) SRAM. Local SRAM sits over
# the array with short wires, so it is cheaper than an L2 read (~0.35 pJ/bit
# including the crossbar). 0.03-0.08 pJ/bit is a defensible local range.
LOCAL_SRAM_PJ_PER_BIT = (0.03, 0.08)

# A buffer is written once (by the loader) and read once (by the array) per
# k-block, so total accessed bits are 2x the read traffic. The first version of
# this audit counted reads only and therefore understated energy by 2x -- which
# mattered, because at fp16 activations the read-only figure sits just under
# the model's allowance and the real figure does not.
READ_WRITE_MULTIPLIER = 2.0


@dataclass
class LocalSramShape:
    """Physical shape `tile_sram` forces on the memory compiler."""

    n_arrays: int
    n_banks_per_array: int
    bits_per_bank: int
    bits_per_array: int
    total_bits: int
    bits_per_buf_kb: float

    @property
    def total_mb(self) -> float:
        return self.total_bits / 8 / 1024 / 1024

    @property
    def aspect(self) -> str:
        return f"{self.bits_per_bank // 8}:1"

    def as_dict(self) -> Dict[str, object]:
        return {
            "n_arrays": self.n_arrays,
            "n_banks_per_array": self.n_banks_per_array,
            "bits_per_bank": self.bits_per_bank,
            "bits_per_array": self.bits_per_array,
            "total_mb": self.total_mb,
            "redundant_bandwidth_note": (
                "N_BUF buffers are storage, not ports -- the 3:1 read mux per "
                "bank group is where the port cost hides"),
        }


def local_sram_shape(n_arrays: int = 28, side: int = DEFAULT_SIDE,
                     k_block: int = DEFAULT_K_BLOCK,
                     n_buf: int = DEFAULT_N_BUF) -> LocalSramShape:
    """Banks and bits implied by skew-by-address, taken from the RTL.

    `tile_sram` keeps ``n_buf`` buffers per operand, each ``side`` banks of
    ``k_block`` entries of one byte. The bank count is what makes this hard: a
    skew of ``j`` must be readable from a bank whose address differs by ``j``,
    so every bank needs its own address decoder.
    """
    banks = side * n_buf * 2                 # 2 operands: A and B
    bits_per_bank = k_block * 8              # one byte per entry
    per_array = banks * bits_per_bank
    return LocalSramShape(
        n_arrays=n_arrays,
        n_banks_per_array=banks,
        bits_per_bank=bits_per_bank,
        bits_per_array=per_array,
        total_bits=per_array * n_arrays,
        bits_per_buf_kb=k_block * side / 1024.0,
    )


def bandwidth_demand(n_arrays: int = 28, side: int = DEFAULT_SIDE,
                     clock_ghz: float = N5.f_ghz,
                     precisions=((8, 8, "int8/int8"),
                                 (16, 8, "fp16 act / int8 w"),
                                 (16, 4, "fp16 act / fp4 w"))) -> List[Dict]:
    """Bytes/cycle and TB/s the arrays pull, per precision.

    One array step consumes ``side`` activation bytes plus ``side`` weight
    bytes, every cycle it is not stalled. Summed over arrays this is the
    aggregate local-SRAM read rate -- the number that has to be supported by
    banking, and the one that turns into power.
    """
    rows = []
    for a_bits, b_bits, label in precisions:
        per_array = side * (a_bits + b_bits) // 8
        total = per_array * n_arrays
        tb = total * clock_ghz * 1e9 / 1e12
        lo, hi = LOCAL_SRAM_PJ_PER_BIT
        # Energy covers read *and* write: the loader fills each buffer and the
        # array drains it, so both happen once per k-block.
        bits_per_s = tb * 1e12 * 8 * READ_WRITE_MULTIPLIER
        rows.append({
            "label": label,
            "bytes_per_cycle_per_array": per_array,
            "bytes_per_cycle": total,
            "tb_per_s": tb,
            "power_low_w": bits_per_s * lo * 1e-12,
            "power_high_w": bits_per_s * hi * 1e-12,
        })
    return rows


def area_three_ways(shape: LocalSramShape) -> List[Dict]:
    """Local-SRAM area under three different assumptions about periphery.

    ``bitcell x 1.6`` is what `area_power.sram_area_mm2` charges for L2: a
    large, well-shaped macro where periphery is amortised. It is **not**
    valid for 2 Kbit banks. The x6 column is a periphery-dominated small-macro
    estimate; the flip-flop column is what the RTL builds today (Yosys infers
    no memory here, so every bit is a DFF).

    The spread is the point: the same 5.25 MB costs 1.5 or 29 mm2 depending on
    macro shape, and the model currently assumes the good one everywhere.
    """
    rows = []
    for label, um2_per_bit, note in [
        ("bitcell x1.6 (L2-shaped)", N5.sram_um2_per_bit * N5.sram_macro_eff,
         "what area_power charges -- optimistic for 2 Kbit banks"),
        ("bitcell x6 (small macros)", N5.sram_um2_per_bit * 6.0,
         "periphery-dominated 2 Kbit banks; closer to real"),
        ("flip-flop (DFF per bit)", 20.02 / 30.0,
         "what Yosys builds now: sky130 DFF scaled to N5"),
    ]:
        mm2 = shape.total_bits * um2_per_bit / MM2
        rows.append({"label": label, "um2_per_bit": um2_per_bit,
                     "mm2": mm2, "note": note})
    return rows


def audit(n_arrays: int = 28, side: int = DEFAULT_SIDE,
          k_block: int = DEFAULT_K_BLOCK, n_buf: int = DEFAULT_N_BUF,
          l2_mb: float = 64.0) -> Dict[str, object]:
    cfg = ChipConfig()
    area = area_estimate(cfg)
    shape = local_sram_shape(n_arrays, side, k_block, n_buf)
    rows = area_three_ways(shape)
    bw = bandwidth_demand(n_arrays, side)

    # What the fabric's 1.6x overhead factor implicitly budgets for local SRAM.
    raw_mac = area.fabric_mm2 / 1.6
    overhead_budget = area.fabric_mm2 - raw_mac

    return {
        "shape": shape.as_dict(),
        "l2_mb": l2_mb,
        "l2_mm2": sram_area_mm2(cfg, l2_mb),
        "die_mm2": area.die_mm2,
        "overhead_budget_mm2": overhead_budget,
        "local_area": rows,
        "bandwidth": bw,
        "per_mm2_bandwidth_density": [
            {"label": r["label"],
             "bytes_per_cycle_per_mm2": bw[0]["bytes_per_cycle"] / r["mm2"],
             "mm2": r["mm2"]}
            for r in rows
        ],
    }


def main() -> int:
    a = audit()
    s = a["shape"]
    print("=" * 74)
    print("SRAM audit: capacity, area, bandwidth, shape")
    print("=" * 74)

    print("\n-- 1. capacity --")
    print(f"  L2                  {a['l2_mb']:.0f} MB -> {a['l2_mm2']:.1f} mm2 "
          f"({100 * a['l2_mm2'] / a['die_mm2']:.1f}% of a {a['die_mm2']:.0f} mm2 die)")
    print(f"  per-array buffers   {s['n_arrays']} arrays x "
          f"{s['bits_per_array'] / 1024 / 1024:.2f} Mbit = {s['total_mb']:.2f} MB")
    print("  verdict: capacity is NOT the constraint. 5 MB of local buffer")
    print("  against 64 MB of L2 is plainly affordable.")

    print("\n-- 2. shape (this is what makes area uncertain) --")
    print(f"  banks per array     {s['n_banks_per_array']}  "
          f"({DEFAULT_SIDE} per buffer x {DEFAULT_N_BUF * 2} buffers)")
    print(f"  bits per bank       {s['bits_per_bank']:,}  "
          f"({DEFAULT_K_BLOCK} deep x 8 wide, {DEFAULT_K_BLOCK}:1 aspect)")
    print(f"  a {s['bits_per_bank'] / 1024:.0f} Kbit, "
          f"{DEFAULT_K_BLOCK}:1 bank is far below the efficient macro size")
    print(f"  (16-512 Kbit, roughly square), so periphery dominates its area.")
    print(f"  Cause: skew-by-address needs a separate address per bank.")

    print("\n-- 3. area, three assumptions --")
    for r in a["local_area"]:
        print(f"  {r['label']:<28} {r['um2_per_bit']:7.3f} um2/bit "
              f"-> {r['mm2']:6.1f} mm2   {r['note']}")
    lo = a["local_area"][0]["mm2"]
    mid = a["local_area"][1]["mm2"]
    hi = a["local_area"][2]["mm2"]
    print(f"\n  the spread is {hi / lo:.0f}x on the same {s['total_mb']:.2f} MB. "
          f"The model charges the {lo:.1f} mm2")
    print(f"  column everywhere, which assumes an L2-shaped macro.")
    print(f"  the fabric's 1.6x overhead factor leaves "
          f"{a['overhead_budget_mm2']:.0f} mm2 for local SRAM +")
    print(f"  wiring + clock + whitespace, so even the small-macro column "
          f"({mid:.1f} mm2) fits.")
    print(f"  verdict: area is NOT binding, but it is {mid / lo:.1f}x less safe "
          f"than the {lo:.1f} mm2 figure suggests.")

    print("\n-- 4. bandwidth --")
    print(f"  {'precision':<18} {'B/cyc/array':>12} {'B/cyc total':>12} "
          f"{'TB/s':>7} {'power W':>10}")
    for r in a["bandwidth"]:
        print(f"  {r['label']:<18} {r['bytes_per_cycle_per_array']:>12} "
              f"{r['bytes_per_cycle']:>12} {r['tb_per_s']:>7.2f} "
              f"{r['power_low_w']:>4.1f}-{r['power_high_w']:<5.1f}")
    p_lo = min(r["power_low_w"] for r in a["bandwidth"])
    p_hi = max(r["power_high_w"] for r in a["bandwidth"])
    print("\n  This is 10-16 TB/s of on-die SRAM read traffic. For scale,")
    print("  an H100's whole L2 is ~12 TB/s. The arrays are reading their local")
    print("  buffers faster than a flagship GPU reads its L2 -- which is")
    print("  expected for local storage, but it is the real cost driver:")
    print("  bandwidth, not bits.")

    print("\n-- 5. the honest conclusion --")
    print(f"  Capacity:  fine. {s['total_mb']:.1f} MB local + "
          f"{a['l2_mb']:.0f} MB L2 is affordable.")
    print(f"  Area:      fine, but {lo:.1f}-{mid:.1f} mm2 not {lo:.1f}, and the "
          f"model's 1.6x")
    print("             periphery factor assumes an L2-shaped macro that")
    print("             skew-by-address cannot use.")
    print("  Bandwidth: the binding resource. 10-16 TB/s aggregate, and the")
    print("             per-bank arrangement (2 Kbit, deep and narrow) is the")
    print("             part most likely to force a redesign.")
    allowance_cfg = ChipConfig()
    allowance = power_estimate(allowance_cfg, allowance_cfg.util_sustained,
                               area_estimate(allowance_cfg).die_mm2).sram_w
    print(f"  Energy:    the model allows a flat {allowance:.1f} W "
          f"({allowance_cfg.sram_dyn_fraction:.0%} of compute).")
    print(f"             Reads+writes at 0.03-0.08 pJ/bit cost "
          f"{p_lo:.1f}-{p_hi:.1f} W, so:")
    over = [r for r in a["bandwidth"] if r["power_high_w"] > allowance]
    if over:
        names = ", ".join(r["label"] for r in over)
        print(f"             the pessimistic end exceeds it for: {names}.")
        print(f"             At the optimistic end everything fits. The flat 15%")
        print(f"             rule is therefore not safe at fp16 activations -- it")
        print(f"             should scale with bytes moved, not with compute energy.")
    else:
        print(f"             all precisions fit, but the margin is thin.")
    print("\n  What is NOT modelled: bank-conflict rate, the 3:1 read mux area,")
    print("  and whether a compiler can even build a 2 Kbit x 8 macro. Those")
    print("  need a real SRAM compiler, which this project does not have.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
