#!/usr/bin/env python3
"""Generate a Sky130 liberty file from the PDK's LEF data.

Why LEF and not the PDK's own .lib: the PyPI `sky130` package ships the
standard-cell library as LEF/GDS/SPICE but **no liberty timing file**. LEF
carries `SIZE <w> BY <h>` per cell, which is exactly the *area* we need to cost
a design. Timing is not modelled; the liberty emitted here has a nominal delay so
that `abc -liberty` will run.

This is enough to answer the one question that matters right now: with real
Sky130 cells (real AOI/OAI complex gates, real cell sizes), what is the area of
one PE, and how does it compare with the generic-gate estimate and with
`area_power.mac_um2`?

    python3 sim/make_sky130_lib.py [--pdk DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_PDK = Path("/tmp/sk_x/sky130/src/sky130_fd_sc_hd")
DEFAULT_OUT = Path("/tmp/sky_lib/sky130_fd_sc_hd_1v8.lib")

# Pins are declared per function so the liberty is at least structurally usable.
_FUNCTIONS = {
    "inv": "!A",
    "buf": "A",
    "nand2": "!(A&B)",
    "nand3": "!(A&B&C)",
    "nand4": "!(A&B&C&D)",
    "nor2": "!(A|B)",
    "nor3": "!(A|B|C)",
    "nor4": "!(A|B|C|D)",
    "and2": "A&B",
    "and3": "A&B&C",
    "or2": "A|B",
    "or3": "A|B|C",
    "xor2": "A^B",
    "xnor2": "!(A^B)",
    "mux2": "((A&S)|(B&!S))",
    "a21oi": "!((A&B)|C)",
    "a21o": "(A&B)|C",
    "o21ai": "!((A|B)&C)",
    "o21a": "(A|B)&C",
    "a22oi": "!((A&B)|(C&D))",
    "o22ai": "!((A|B)&(C|D))",
}

_INPUTS = {
    "inv": "A", "buf": "A",
    "nand2": "A B", "nand3": "A B C", "nand4": "A B C D",
    "nor2": "A B", "nor3": "A B C", "nor4": "A B C D",
    "and2": "A B", "and3": "A B C", "or2": "A B", "or3": "A B C",
    "xor2": "A B", "xnor2": "A B", "mux2": "A B S",
    "a21oi": "A B C", "a21o": "A B C", "o21ai": "A B C", "o21a": "A B C",
    "a22oi": "A B C D", "o22ai": "A B C D",
}


def parse_lef_areas(pdk: Path) -> dict:
    """Return {cell_name: area_um2} for every non-magic LEF in the PDK."""
    areas = {}
    for lef in pdk.glob("cells/*/*.lef"):
        if ".magic." in lef.name:
            continue
        text = lef.read_text(errors="ignore")
        m = re.search(r"MACRO\s+(\S+)", text)
        s = re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", text)
        if m and s:
            areas[m.group(1)] = float(s.group(1)) * float(s.group(2))
    return areas


def classify(name: str):
    """Split 'sky130_fd_sc_hd__nand2_1' into (family, drive_strength)."""
    base = name.split("__", 1)[-1]
    if "_" not in base:
        return None, None
    fam, _, drive = base.rpartition("_")
    return fam, drive


def emit_liberty(areas: dict) -> str:
    lines = [
        'library ("sky130_fd_sc_hd") {',
        '  delay_model : table_lookup ;',
        '  time_unit : "1ns" ;',
        '  capacitive_load_unit (1,pf) ;',
        '  default_max_transition : 1.0 ;',
        '  default_fanout_load : 1.0 ;',
        '',
    ]
    count = 0
    for name, area in sorted(areas.items()):
        fam, drive = classify(name)
        fn = _FUNCTIONS.get(fam)
        inp = _INPUTS.get(fam)
        if not fn or not inp:
            continue
        # Nominal delay: drives are unit-area-ish, so a flat 0.1 ns keeps abc
        # from doing anything clever. Area is the only field we trust.
        lines.append(f"  cell ({name}) {{")
        lines.append(f"    area : {area:.6f} ;")
        for pin in inp.split():
            lines.append(f"    pin ({pin}) {{")
            lines.append("      direction : input ;")
            lines.append("      capacitance : 0.002 ;")
            lines.append("    }")
        lines.append("    pin (X) {")
        lines.append(f'      direction : output ;')
        lines.append(f'      function : "{fn}" ;')
        lines.append("      max_capacitance : 0.2 ;")
        lines.append(f"      timing () {{")
        lines.append('        related_pin : "' + " ".join(inp.split()) + '" ;')
        lines.append("        cell_rise (scalar) { values (\"0.1\"); }")
        lines.append("        rise_transition (scalar) { values (\"0.1\"); }")
        lines.append("        cell_fall (scalar) { values (\"0.1\"); }")
        lines.append("        fall_transition (scalar) { values (\"0.1\"); }")
        lines.append("      }")
        lines.append("    }")
        lines.append("  }")
        count += 1
    lines.append("}")
    return "\n".join(lines) + "\n", count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdk", type=Path, default=DEFAULT_PDK)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    if not args.pdk.exists():
        print(f"PDK not found: {args.pdk}", file=sys.stderr)
        print("Download it with: pip download --no-deps sky130 "
              "-i https://pypi.tuna.tsinghua.edu.cn/simple", file=sys.stderr)
        return 1

    areas = parse_lef_areas(args.pdk)
    text, count = emit_liberty(areas)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)

    (args.out.parent / "areas.json").write_text(json.dumps(areas, indent=0))
    print(f"parsed {len(areas)} LEF cells, emitted {count} combinational cells")
    print(f"wrote {args.out}  ({len(text) / 1024:.0f} KB)")
    for probe in ("sky130_fd_sc_hd__nand2_1", "sky130_fd_sc_hd__xor2_1",
                  "sky130_fd_sc_hd__a21oi_1"):
        if probe in areas:
            print(f"  {probe:36} {areas[probe]:6.2f} um^2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
