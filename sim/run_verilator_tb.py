#!/usr/bin/env python3
"""Build and run the standalone Verilator C++ testbench.

    python3 sim/run_verilator_tb.py             # S = 8
    ARRAY_S=128 python3 sim/run_verilator_tb.py # the real array size

Environment:
  ARRAY_S   array side (default 8)
  K_BLOCK   unused here; this bench targets sys_array only

Toolchain: cocotb 2.1 needs Verilator >= 5.028 and only 5.020 is available, so
this drives the DUT through the Verilator C++ API directly. That also removes the
Python bridge from the inner loop, which is why S=128 is feasible at all.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VROOT = Path("/home/gwm/tools/verilator-deb/usr/share/verilator")
VBIN = Path("/home/gwm/tools/verilator-deb/usr/bin")


def main() -> int:
    side = int(os.environ.get("ARRAY_S", "8"))
    build = ROOT / "sim" / f"obj_s{side}"
    build.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["VERILATOR_ROOT"] = str(VROOT)
    env["PATH"] = f"{VBIN}:" + env.get("PATH", "")

    sources = [str(ROOT / "rtl/mac_pe.sv"), str(ROOT / "rtl/sys_array.sv")]

    # ---- verilate ----------------------------------------------------------
    cmd = [
        str(VBIN / "verilator"),
        "--cc", "--exe", "--build",
        "-Wno-fatal",
        "-O3",
        "--top-module", "sys_array",
        f"-GS={side}",
        "-GW_ACC=32",
        "-CFLAGS", f"-DVERILATOR_SIDE={side} -O2",
        "-Mdir", str(build),
        "-o", f"tb_s{side}",
        "--timing",
        *sources,
        str(ROOT / "sim" / "tb_array.cpp"),
    ]
    print(f"[verilate] S={side}")
    r = subprocess.run(cmd, env=env, cwd=build)
    if r.returncode != 0:
        print("verilator failed", file=sys.stderr)
        return r.returncode

    # ---- run ---------------------------------------------------------------
    # Verilator's flattened model for a large array can exceed the default
    # 8 MB stack; the generated makefile wraps builds in `ulimit -s unlimited`
    # for the same reason. Do the same for the run.
    exe = build / f"tb_s{side}"
    print(f"[run] {exe}")
    r = subprocess.run(
        ["bash", "-c", f"ulimit -s unlimited 2>/dev/null; exec {exe}"],
        env=env, cwd=build)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
