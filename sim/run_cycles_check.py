#!/usr/bin/env python3
"""Build and run tb_cycles.cpp: measure array_layer and compare with cycles.py.

    python3 sim/run_cycles_check.py              # S=8, KB=16, N_KB=3
    ARRAY_S=16 K_BLOCK=16 N_KB=8 python3 sim/run_cycles_check.py

Then prints the model's prediction for the same configuration so the two can be
compared side by side. This is the model-validation loop referenced in
docs/cycles.md.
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
    kb = int(os.environ.get("K_BLOCK", "16"))
    n_kb = int(os.environ.get("N_KB", "3"))
    build = ROOT / "sim" / f"obj_cyc_s{side}_kb{kb}_n{n_kb}"
    build.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["VERILATOR_ROOT"] = str(VROOT)
    env["PATH"] = f"{VBIN}:" + env.get("PATH", "")

    sources = [
        str(ROOT / "rtl/mac_pe.sv"),
        str(ROOT / "rtl/sys_array.sv"),
        str(ROOT / "rtl/tile_sram.sv"),
        str(ROOT / "rtl/acc_drain.sv"),
        str(ROOT / "rtl/array_layer.sv"),
        str(ROOT / "sim/tb_cycles.cpp"),
    ]
    cmd = [
        str(VBIN / "verilator"),
        "--cc", "--exe", "--build",
        "-Wno-fatal", "-O3",
        "--top-module", "array_layer",
        f"-GS={side}", f"-GK_BLOCK={kb}", f"-GN_KB={n_kb}", "-GW_ACC=32",
        "-CFLAGS",
        f"-DP_S={side} -DP_K_BLOCK={kb} -DP_N_KB={n_kb} -O2",
        "-Mdir", str(build),
        "-o", "tb_cycles",
        "--timing",
        *sources,
    ]
    print(f"[verilate] S={side} K_BLOCK={kb} N_KB={n_kb}")
    r = subprocess.run(cmd, env=env, cwd=build)
    if r.returncode != 0:
        return r.returncode

    exe = build / "tb_cycles"
    print(f"[run] {exe}")
    r = subprocess.run(
        ["bash", "-c", f"ulimit -s unlimited 2>/dev/null; exec {exe}"],
        env=env, cwd=build)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
