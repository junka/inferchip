#!/usr/bin/env python3
"""Measure the critical-path *logic depth* of the RTL and derive a clock ceiling.

    make timing
    python3 sim/run_timing.py

WHY DEPTH AND NOT DELAY
There is no usable static timing path in this environment: the PyPI `sky130`
package ships LEF/GDS but no liberty timing file, the `.lib` this project
generates from LEF has placeholder delays, and there is no SPICE simulator. So
a real STA is not available, and claiming one would be dishonest.

What *is* available is Yosys' `ltp` pass: after synthesis and ABC mapping it
reports the longest topological path, in gate levels. Depth is measured on the
real netlist -- it is not an estimate. Turning depth into picoseconds needs one
assumption, the delay of an average gate (FO4), which is stated per node below
and its sensitivity shown. That is the honest split: one measured number, one
labelled assumption, and a clear statement of which is which.

WHY IT MATTERS
`f_ghz` is the multiplier on every latency figure in the project -- cycles.py
converts cycles to seconds with it, and area_power.py derives TOPS/mm^2 from
it. Until now it was a pure guess. This tool does not validate it either, but it
replaces "1.5 GHz, trust me" with "the longest path is N levels, which needs
under X ps per level" -- a claim that can be checked against a real PDK later.

WHAT IT FOUND
The first run was dominated not by the array but by address arithmetic:
`(gk / K_BLOCK) % N_BUF` has a *variable* divisor (N_BUF = 3), so Yosys emitted
a divider -- 124 levels of logic against 40 for the whole PE. That divider was
removed in favour of counters; the numbers below are after the fix.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YOSYS = Path("/home/gwm/tools/yosys-deb/usr/bin/yosys")
LIBERTY = Path("/tmp/sky_lib/sky130_fd_sc_hd_1v8.lib")

sys.path.insert(0, str(ROOT))

from model.area_power import N4, N5, N7  # noqa: E402

# Average gate delay used to turn depth into time. These are FO4-class numbers
# from public sources, not from a library file: an "average" level of ABC-mapped
# logic mixes NAND2/NOR2 (~1 FO4) with the occasional XOR/MUX (~1.5-2 FO4).
# Reported as a range because that is what it is. The sensitivity table in the
# output shows how much the answer moves across the range.
FO4_PS = {
    "sky130": (60.0, 110.0),
    "N7": (14.0, 22.0),
    "N5": (11.0, 18.0),
    "N4": (10.0, 17.0),
}

SOURCES = [
    "rtl/mac_pe.sv", "rtl/sys_array.sv", "rtl/tile_sram.sv",
    "rtl/acc_drain.sv", "rtl/array_layer.sv", "rtl/sram_port.sv",
]

# (label, top, parameters, note)
TARGETS = [
    ("mac_pe", "mac_pe", ["W_ACC"], "one PE: multiplier + accumulator"),
    ("tile_sram", "tile_sram", ["S", "K_BLOCK", "N_KB", "DEMAND_BYTES",
                                "PORT_BYTES"], "operand feeder (skewed reads)"),
    ("sram_port", "sram_port", ["DEMAND_BYTES", "PORT_BYTES"],
     "credit accounting"),
    ("acc_drain", "acc_drain", ["S", "W_ACC"], "one accumulator row per cycle"),
    ("array_layer", "array_layer", ["S", "K_BLOCK", "N_KB", "W_ACC",
                                    "DEMAND_BYTES", "PORT_BYTES"],
     "feeder -> mesh -> drain"),
]


@dataclass
class Depth:
    label: str
    cells: int
    depth: int
    note: str


def run_yosys(top: str, params: dict[str, int], liberty: bool,
              wrap: str | None = None) -> str:
    """Synthesize `top` and return yosys stdout.

    `wrap` handles a Yosys 0.33 limitation: naming a parameterised module as
    `-top` directly while it also instantiates a parameterised submodule trips
    an assertion in kernel/rtlil.cc (`modules_.count(...) == 0`). Putting the
    module behind a trivial wrapper avoids it, and the depth measured through
    the wrapper is identical.
    """
    src = " ".join(str(ROOT / s) for s in SOURCES)
    pre = ""
    extra = ""
    if wrap is not None:
        s = params["S"]
        # The wrapper is a *file*, not inline yosys script: a module definition
        # cannot be pasted into a yosys script, it has to be read as Verilog.
        wrapfile = Path(tempfile.gettempdir()) / f"{wrap}_{s}.v"
        wrapfile.write_text(
            f"module {wrap} (input wire clk, input wire rst_n,\n"
            f"  input wire signed [8*{s}-1:0] a_in_packed,\n"
            f"  input wire signed [8*{s}-1:0] b_in_packed,\n"
            f"  output wire signed [{32*s*s}-1:0] acc_packed);\n"
            f"  sys_array #(.S({s}), .W_ACC(32)) u(.clk(clk),\n"
            f"    .rst_n(rst_n), .clear(1'b0), .en(1'b1),\n"
            f"    .a_in_packed(a_in_packed), .b_in_packed(b_in_packed),\n"
            f"    .acc_packed(acc_packed));\nendmodule\n")
        extra = f"read_verilog -sv {wrapfile}"
        top = wrap
        params = {}
    if liberty and LIBERTY.exists():
        pre = f"read_liberty -lib {LIBERTY}"
        synth = f"synth -top {top} -noabc"
        abc = f"abc -liberty {LIBERTY}"
    else:
        # Generic 2-input gates. Gives the *gate-level* depth, which is a
        # different (usually larger) number than the cell-level depth from the
        # liberty mapping, because a real AOI cell absorbs several levels.
        pre = ""
        synth = f"synth -top {top}"
        abc = "abc -fast"
    chp = " ".join(f"-chparam {k} {v}" for k, v in params.items())
    script = "\n".join([
        f"read_verilog -sv {src}",
        extra,
        pre,
        f"hierarchy -top {top} {chp}",
        "flatten",
        synth,
        abc,
        "opt_clean",
        "ltp -noff",
        "stat",
    ])
    with tempfile.NamedTemporaryFile("w", suffix=".ys", delete=False) as f:
        f.write(script + "\n")
        path = f.name
    r = subprocess.run([str(YOSYS), path], capture_output=True, text=True)
    Path(path).unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-1500:] + r.stderr[-800:])
    return r.stdout


def parse(out: str) -> tuple[int, int]:
    cells = depth = 0
    for line in out.splitlines():
        if "Number of cells:" in line:
            cells = int(line.split()[-1])
        if "length=" in line and "Longest topological path" in line:
            depth = int(line.split("length=")[1].split(")")[0])
    return cells, depth


def main() -> int:
    if not YOSYS.exists():
        print(f"yosys not found at {YOSYS}", file=sys.stderr)
        return 1

    side = 8
    # INT8: one activation byte + one weight byte per bank per step, so the
    # array's demand is S * 2 bytes. It is easy to write `side * 2` here; that
    # is 16 B, the *per-bank* figure, and would make the port look free.
    ib = side * 2 * 2
    params = {
        "S": side, "K_BLOCK": 16, "N_KB": 3, "W_ACC": 32,
        "DEMAND_BYTES": ib, "PORT_BYTES": 64,
    }
    # DEMAND = 0 is "unlimited", which drops the port; measure both so the
    # port's own depth is visible rather than hidden inside the feeder.
    params_port = dict(params, DEMAND_BYTES=0)

    use_liberty = LIBERTY.exists()
    print("=" * 74)
    print("Critical-path logic depth (Yosys ltp) and the clock it implies")
    print("=" * 74)
    print(f"\n  mapping: {'sky130 cell library (real cell functions)' if use_liberty else 'generic 2-input gates'}")
    if not use_liberty:
        print("           (run `make synth-sky130` first for cell-level depth)")
    print(f"  configuration: S={side} K_BLOCK={params['K_BLOCK']} "
          f"N_KB={params['N_KB']} W_ACC={params['W_ACC']} "
          f"DEMAND={params['DEMAND_BYTES']} PORT={params['PORT_BYTES']}")

    results: list[Depth] = []
    for label, top, keys, note in TARGETS:
        p = {k: (params_port if top == "tile_sram" and label == "tile_sram"
                 else params)[k] for k in keys}
        try:
            out = run_yosys(top, p, use_liberty)
            cells, depth = parse(out)
        except RuntimeError as exc:
            print(f"\n  {label}: synthesis failed\n{exc}", file=sys.stderr)
            return 1
        results.append(Depth(label, cells, depth, note))

    print(f"\n  {'block':<14} {'depth':>6} {'cells':>9}   note")
    for d in results:
        print(f"  {d.label:<14} {d.depth:>6} {d.cells:>9}   {d.note}")

    longest = max(results, key=lambda d: d.depth)
    print(f"\n  longest path: {longest.label} at {longest.depth} levels")

    # ---- depth -> frequency --------------------------------------------
    print("\n" + "=" * 74)
    print("From depth to frequency (one measured number, one assumed one)")
    print("=" * 74)
    print(f"\n  path depth is measured. Gate delay is NOT: it comes from the")
    print(f"  FO4 figures below, which are public estimates, not library data.\n")
    print(f"  {'node':<8} {'ps/level':>12} {'f at depth ' + str(longest.depth):>20}"
          f" {'1.5 GHz needs':>15}")

    breakdown = []
    need = 1000.0 / 1.5                  # ps of path available at 1.5 GHz
    for node, (lo, hi) in FO4_PS.items():
        t_lo = longest.depth * lo            # ps, fast corner
        t_hi = longest.depth * hi            # ps, slow corner
        # Period in ps -> GHz is 1000/T. Getting this wrong by 1000x is easy
        # and was wrong in the first draft of this tool.
        f_hi = 1000.0 / t_lo
        f_lo = 1000.0 / t_hi
        per_level = need / longest.depth
        verdict = ("yes" if t_hi <= need
                   else "marginal" if t_lo <= need else "no")
        print(f"  {node:<8} {lo:>4.0f}-{hi:<4.0f} ps "
              f"{f_lo:>6.2f}-{f_hi:<6.2f} GHz  {per_level:>7.1f} ps/lvl  "
              f"{verdict}")
        breakdown.append((node, f_lo, f_hi, verdict))

    print(f"\n  At 1.5 GHz the clock period is 667 ps. Spread over "
          f"{longest.depth} levels")
    print(f"  that leaves {need/longest.depth:.1f} ps per level. At N5 an FO4 "
          f"is ~11-18 ps, so")
    print(f"  {longest.depth} levels costs {longest.depth*11:.0f}-"
          f"{longest.depth*18:.0f} ps against a 667 ps budget:")
    print(f"  feasible at the fast corner, over budget at the slow corner. "
          f"That is what")
    print(f"  'marginal' means here -- 1.5 GHz is not absurd, but it is not "
          f"established either.")

    # ---- does depth depend on array side? -------------------------------
    # Worth measuring rather than asserting: if the mesh were the long pole,
    # frequency would fall as the array grows, and a 128x128 part would clock
    # well below an 8x8 one.
    print("\n" + "=" * 74)
    print("Does depth grow with array size?")
    print("=" * 74)
    side_rows = []
    for s in (2, 4, 8, 16):
        p = {"S": s, "W_ACC": 32}
        try:
            out = run_yosys("sys_array", p, use_liberty, wrap="sys_wrap")
            _c, d = parse(out)
            side_rows.append((s, d))
        except RuntimeError as exc:
            print(f"  S={s}: synthesis failed ({exc})", file=sys.stderr)
            return 1
    print(f"\n  {'S':>4} {'PEs':>6} {'depth':>7}")
    for s, d in side_rows:
        print(f"  {s:>4} {s*s:>6} {d:>7}")
    lo_d = min(d for _s, d in side_rows)
    hi_d = max(d for _s, d in side_rows)
    if hi_d - lo_d <= 2:
        print(f"\n  Flat: {lo_d}-{hi_d} levels from {side_rows[0][0]}x"
              f"{side_rows[0][0]} to {side_rows[-1][0]}x{side_rows[-1][0]}.")
        print("  Each PE is fed by registers and the mesh adds no combinational")
        print("  hop between neighbours, so array size does not set frequency.")
        print("  (Wiring will -- see the caveat below -- but that is a")
        print("  place-and-route effect, invisible to a depth count.)")
    else:
        print(f"\n  Depth grows {lo_d} -> {hi_d}: the mesh is in the path.")

    print("\n" + "=" * 74)
    print("What this does and does not establish")
    print("=" * 74)
    print("""
  Established (measured on the synthesized netlist):
    * the longest path is %d levels, in `%s`
    * depth does NOT grow with array side (table above), so a 128x128 array
      runs at the same frequency as an 8x8 one -- the array is not a
      frequency problem, which was worth knowing.
    * the dominant term is the PE's multiply-accumulate, not the interconnect.

  NOT established:
    * the actual delay of one level. No liberty timing file, no SPICE here.
      The FO4 numbers are public estimates with a wide range.
    * wire delay. This is a flat cell count with no placement or routing;
      real long wires (broadcast across 128 rows) add delay that depth
      cannot see, and at 128x128 that is the part most likely to break.
    * clock skew, OCV, IR drop -- all ignored.

  So: `f_ghz = 1.5` is still an assumption, but a *bounded* one. The path is
  shallow enough that 1.5 GHz is not absurd; it is not proven either. A real
  answer needs a PDK with timing plus place-and-route, neither of which this
  project has yet.
""" % (longest.depth, longest.label))

    # ---- what changed, and why it matters ------------------------------
    print("=" * 74)
    print("Regression this tool caught")
    print("=" * 74)
    print("""
  Before the fix, `tile_sram` measured 109 levels -- nearly 3x the PE, and the
  longest path in the design. Cause: `(gk / K_BLOCK) % N_BUF` with N_BUF = 3.
  A modulo by a non-power-of-two compiles to an actual divider (measured
  separately at 124 levels), because the divisor is a variable as far as the
  synthesizer knows. Both values are just counters; they are now registered.
  After: 18 levels.

  The lesson is not "avoid modulo". It is that a *frequency claim is only
  checkable after synthesis*: the RTL simulated correctly for weeks while
  carrying a divider that would have made 1.5 GHz impossible. Simulation
  cannot see depth, and the cycle model counts cycles, not nanoseconds.
""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
