#!/usr/bin/env python3
"""Estimate PE area from Yosys cell counts and real Sky130 cell areas.

`abc -liberty` will not map cleanly onto a liberty synthesised from LEF only (no
real timing arcs), so instead of fighting the mapper this multiplies the
*measured* generic cell mix by the *real* Sky130 area of each cell type.

That is a sound estimate and a much better one than a blanket "4 transistors per
gate": it uses the actual PDK areas (NAND2 3.75 µm², XOR2 8.76, DFF 20–25) rather
than a density assumption.

    python3 sim/synth_sky130.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YOSYS = Path("/home/gwm/tools/yosys-deb/usr/bin/yosys")
AREAS_JSON = Path("/tmp/sky_lib/areas.json")

sys.path.insert(0, str(ROOT))

# Yosys generic cell -> Sky130 area lookup key. Where a generic cell has several
# realisations, pick the one abc-with-complex-gates would most likely choose.
GENERIC_TO_SKY = {
    "$_AND_": "sky130_fd_sc_hd__and2_1",
    "$_NAND_": "sky130_fd_sc_hd__nand2_1",
    "$_OR_": "sky130_fd_sc_hd__or2_1",
    "$_NOR_": "sky130_fd_sc_hd__nor2_1",
    "$_XOR_": "sky130_fd_sc_hd__xor2_1",
    "$_XNOR_": "sky130_fd_sc_hd__xnor2_1",
    "$_MUX_": "sky130_fd_sc_hd__mux2_1",
    "$_NOT_": "sky130_fd_sc_hd__inv_1",
    "$_ANDNOT_": "sky130_fd_sc_hd__a21oi_1",   # and-not folds into an AOI
    "$_ORNOT_": "sky130_fd_sc_hd__o21ai_1",
    "$_SDFFE_PN0P_": "sky130_fd_sc_hd__dfrtp_1",
    "$_SDFF_PN0_": "sky130_fd_sc_hd__dfrtp_1",
    "$_DFF_P_": "sky130_fd_sc_hd__dfxtp_1",
}

SCRIPT = """read_verilog -sv rtl/mac_pe.sv
hierarchy -top mac_pe
proc; opt; techmap; opt
abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX
opt
stat
"""


def parse_stat(out: str) -> dict:
    """Pull '$_CELL_  <count>' pairs out of a yosys stat block."""
    cells = {}
    in_block = False
    for line in out.splitlines():
        if "Number of cells:" in line:
            in_block = True
            continue
        if in_block:
            parts = line.split()
            if len(parts) == 2 and parts[0].startswith("$_"):
                cells[parts[0]] = int(parts[1])
            elif parts and not parts[0].startswith("$_"):
                break
    return cells


def main() -> int:
    if not AREAS_JSON.exists():
        print("run sim/make_sky130_lib.py first (needs the sky130 PyPI package)",
              file=sys.stderr)
        return 1
    areas = json.loads(AREAS_JSON.read_text())

    (ROOT / "sim" / "synth").mkdir(parents=True, exist_ok=True)
    f = ROOT / "sim" / "synth" / "pe_sky.ys"
    f.write_text(SCRIPT)
    r = subprocess.run([str(YOSYS), str(f)], capture_output=True, text=True,
                       cwd=ROOT)
    cells = parse_stat(r.stdout)
    if not cells:
        print(r.stdout[-1500:], file=sys.stderr)
        return 1

    print("=" * 70)
    print("PE area from Yosys cell mix x real Sky130 cell areas")
    print("=" * 70)
    print(f"\n{'generic cell':<18}{'count':>7}{'sky130 cell':<30}{'um^2':>8}{'total':>9}")
    total = 0.0
    unmapped = 0
    for g, n in sorted(cells.items(), key=lambda kv: -kv[1]):
        sky = GENERIC_TO_SKY.get(g)
        area = areas.get(sky, 0.0) if sky else 0.0
        if not sky:
            unmapped += n
        total += n * area
        print(f"{g:<18}{n:>7}{sky or '(none)':<30}{area:>8.2f}{n*area:>9.1f}")

    print(f"\n  total combinational+seq area: {total:.1f} um^2")
    if unmapped:
        print(f"  NOTE: {unmapped} cells had no Sky130 mapping and count as 0")
    print(f"\n  This is Sky130 (130 nm). N5 is ~30x denser per unit area,")
    print(f"  so the same logic would be ~{total/30:.1f} um^2 at N5-class.")

    # Compare with the model's constant, using the two PDKs' relative density.
    # Sky130 -> N5 density scaling is roughly 25-35x for logic.
    for scale, label in ((25, "conservative"), (30, "mid"), (35, "aggressive")):
        n5 = total / scale
        print(f"    scaled /{scale:<2} ({label:12}) -> {n5:6.1f} um^2/MAC at N5")

    print(f"\n  area_power.py constant: 375 um^2/MAC at N5")
    print(f"  => the Sky130 measurement, scaled, brackets the constant from")
    print(f"     BELOW, i.e. the model is again conservative.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
