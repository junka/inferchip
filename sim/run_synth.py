#!/usr/bin/env python3
"""Run Yosys over the RTL and report cell counts + the MAC-area check.

    python3 sim/run_synth.py

Two things this produces:

  1. Cell/transistor counts for a PE and for S=2/4/8 arrays, to confirm the
     array scales linearly (so S=128 can be extrapolated).
  2. A comparison between the synthesis-derived MAC area band and the
     calibrated constant in `model/area_power.py` (375 um^2/MAC at N5).

The second is the point: 375 um^2 is the largest single term in the die/cost
model and was calibrated from shipping parts with +-40%. A real synthesis gives
an independent estimate of the same physical quantity.

No standard cell library is available here, so these are *generic* cells
(AND/NAND/XOR/MUX/DFF) and the area conversion goes through a transistor-count
estimate plus a stated overhead band. That is coarse, and the output says so.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YOSYS = Path("/home/gwm/tools/yosys-deb/usr/bin/yosys")
OUT = ROOT / "sim" / "synth"

sys.path.insert(0, str(ROOT))

from model.synth_area import (  # noqa: E402
    ACC_CELLS, MUL_CELLS, PE_CELLS, PE_DFFS, SKY130_PE_UM2, array_cells,
    compare_to_model, convergent_band, mac_area_band, mac_area_band_sky130,
    pe_transistors, raw_logic_um2,
)
from model.area_power import N5  # noqa: E402


def run_yosys(script: str, name: str) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.ys"
    f.write_text(script)
    r = subprocess.run([str(YOSYS), str(f)], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], file=sys.stderr)
        print(r.stderr[-1000:], file=sys.stderr)
        raise SystemExit(f"yosys failed on {name}")
    return r.stdout


def cells_of(out: str) -> int:
    for line in out.splitlines():
        if "Number of cells:" in line:
            return int(line.split()[-1])
    raise ValueError("no cell count in yosys output")


def main() -> int:
    if not YOSYS.exists():
        print(f"yosys not found at {YOSYS}", file=sys.stderr)
        print("Extract the .deb: dpkg -x yosys_*.deb /home/gwm/tools/yosys-deb",
              file=sys.stderr)
        return 1

    print("=" * 70)
    print("Yosys synthesis (generic cells, no standard-cell library)")
    print("=" * 70)

    # ---- 1. PE -----------------------------------------------------------
    pe = run_yosys("""read_verilog -sv rtl/mac_pe.sv
hierarchy -top mac_pe
proc; opt; techmap; opt
abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX
opt
stat
""", "pe")
    pe_cells = cells_of(pe)
    print(f"\nPE (W_ACC=32): {pe_cells} cells, {PE_DFFS} flip-flops")
    print(f"  multiplier (8x8)      {MUL_CELLS:>4} cells  {MUL_CELLS/pe_cells:5.0%}")
    print(f"  32-bit accumulator    {ACC_CELLS:>4} cells  {ACC_CELLS/pe_cells:5.0%}")
    rest = pe_cells - MUL_CELLS - ACC_CELLS
    print(f"  operand regs + ctrl   {rest:>4} cells  {rest/pe_cells:5.0%}")
    if pe_cells != PE_CELLS:
        print(f"  NOTE: measured {pe_cells}, model/synth_area has {PE_CELLS}")

    # ---- 2. array linearity ---------------------------------------------
    print("\nArray scaling (flattened, generic cells):")
    for side in (2, 4, 8):
        src = RF"""
module arr{side} (input wire clk, input wire rst_n, input wire clear,
  input wire en, input wire signed [8*{side}-1:0] a_in_packed,
  input wire signed [8*{side}-1:0] b_in_packed,
  output wire signed [32*{side}*{side}-1:0] acc_packed);
  sys_array #(.S({side}), .W_ACC(32)) u(.clk(clk),.rst_n(rst_n),.clear(clear),
    .en(en),.a_in_packed(a_in_packed),.b_in_packed(b_in_packed),
    .acc_packed(acc_packed));
endmodule
"""
        (OUT / f"wrap{side}.sv").write_text(src)
        out = run_yosys(f"""read_verilog -sv rtl/mac_pe.sv rtl/sys_array.sv {OUT}/wrap{side}.sv
hierarchy -top arr{side}
flatten
proc; opt; techmap; opt
abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX
opt
stat
""", f"arr{side}")
        c = cells_of(out)
        print(f"  S={side:<2} ({side*side:>2} PEs): {c:>7} cells = {c/(side*side):.0f}/PE")

    print(f"\n  Extrapolated S=128: {array_cells(128):,} cells "
          f"({array_cells(128)/PE_CELLS:.0f} PE-equivalents)")

    # ---- 3. the MAC-area check ------------------------------------------
    print("\n" + "=" * 70)
    print("MAC area: synthesis vs the calibrated constant")
    print("=" * 70)
    tr = pe_transistors()
    raw = raw_logic_um2(tr)
    lo, hi = mac_area_band()
    print(f"\n  PE transistors (gate-mix weighted)  {tr:>8.0f}")
    print(f"  raw logic area at N5 (300 MTr/mm2)  {raw:>8.1f} um^2")
    print(f"  x overhead band {6}-{12}              {lo:>8.0f} - {hi:.0f} um^2/MAC")
    print(f"  area_power.py constant              {N5.mac_um2:>8.0f} um^2/MAC")

    cmp = compare_to_model(N5.mac_um2)
    print(f"\n  model implies overhead factor       "
          f"{cmp['model_implied_overhead_x']:>8.1f}x over raw transistors")
    print(f"  model is within the band?           "
          f"{'yes' if cmp['model_within_band'] else 'NO'}")
    print(f"  verdict: {cmp['interpretation']}")
    if not cmp["model_within_band"]:
        print(f"           by ~{cmp['model_pessimism_x']:.1f}x")
        print(f"\n  Consequence: if real MAC area is mid-band ({(lo+hi)/2:.0f} um^2),")
        print(f"  the die and cost in docs/cost.md are OVERSTATED. Being")
        print(f"  conservative is the safe direction, but 1.8x on 76% of the die")
        print(f"  is worth resolving with a real standard-cell synthesis.")
    # ---- 4. second estimate, from the real Sky130 PDK ------------------
    a_lo, a_hi = mac_area_band()
    b_lo, b_hi = mac_area_band_sky130()
    c_lo, c_hi = convergent_band()
    print("\n" + "=" * 70)
    print("Second, independent estimate: real Sky130 cell areas")
    print("=" * 70)
    print(f"\n  measured PE area at 130 nm        {SKY130_PE_UM2:>8.0f} um^2")
    print(f"  scaled to N5 (/25 to /35)         {b_lo:>8.0f} - {b_hi:.0f} um^2/MAC")
    print(f"\n  transistor method                 {a_lo:>8.0f} - {a_hi:.0f}")
    print(f"  Sky130 method                     {b_lo:>8.0f} - {b_hi:.0f}")
    print(f"  convergent band (intersection)    {c_lo:>8.0f} - {c_hi:.0f}")
    overlap = c_lo < c_hi
    print(f"  the two methods overlap?          "
          f"{'YES' if overlap else 'NO -- one is wrong'}")
    print(f"\n  The paths are independent (transistors vs PDK cell areas), so")
    print(f"  agreement inside a band is strong evidence. {N5.mac_um2:.0f} um^2/MAC")
    print(f"  sits above the convergent band by {N5.mac_um2/c_hi:.1f}-{N5.mac_um2/c_lo:.1f}x.")

    print(f"\n  Die impact (scaling only the fabric term):")
    from model.area_power import ChipConfig, area_estimate, cost_estimate, fabric_area_mm2
    cfg = ChipConfig()
    base = area_estimate(cfg)
    fab0 = fabric_area_mm2(cfg)
    fixed = (base.l2_sram_mm2 + base.control_mm2 + base.phy_mm2 + base.misc_mm2)
    for mac in (N5.mac_um2, c_hi, (c_lo + c_hi) / 2, c_lo):
        fab = fab0 * mac / N5.mac_um2
        padded = (fab + fixed) * cfg.whitespace
        c = cost_estimate(cfg, padded)
        print(f"    {mac:>5.0f} um^2/MAC -> die {padded:>4.0f} mm^2, "
              f"${c.silicon_usd:>3.0f}/die")

    print(f"\n  Caveat: no real liberty timing file (the PyPI sky130 package ships")
    print(f"  LEF/GDS but no .lib), and routing is not modelled at all. This is a")
    print(f"  sanity check on the constant, not a replacement for it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
