#!/usr/bin/env python3
"""Measure the tiling (edge) loss on real RTL and compare with cycles.py.

    python3 sim/run_edge_check.py                     # S=8, M=N=20
    ARRAY_S=16 EDGE_M=40 EDGE_N=36 python3 sim/run_edge_check.py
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
    m = int(os.environ.get("EDGE_M", "20"))
    n = int(os.environ.get("EDGE_N", "20"))
    build = ROOT / "sim" / f"obj_edge_s{side}_m{m}_n{n}"
    build.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["VERILATOR_ROOT"] = str(VROOT)
    env["PATH"] = f"{VBIN}:" + env.get("PATH", "")

    sources = [
        str(ROOT / "rtl/mac_pe.sv"), str(ROOT / "rtl/sys_array.sv"),
        str(ROOT / "rtl/tile_sram.sv"), str(ROOT / "rtl/acc_drain.sv"),
        str(ROOT / "rtl/array_layer.sv"), str(ROOT / "sim/tb_edge.cpp"),
    ]
    cmd = [
        str(VBIN / "verilator"), "--cc", "--exe", "--build",
        "-Wno-fatal", "-O3", "--top-module", "array_layer",
        f"-GS={side}", f"-GK_BLOCK={kb}", "-GN_KB=1", "-GW_ACC=32",
        "-CFLAGS", f"-DP_S={side} -DP_K_BLOCK={kb} -DP_M={m} -DP_N={n} -O2",
        "-Mdir", str(build), "-o", "tb_edge", "--timing", *sources,
    ]
    print(f"[verilate] S={side} M={m} N={n} K_BLOCK={kb}")
    r = subprocess.run(cmd, env=env, cwd=build)
    if r.returncode != 0:
        return r.returncode
    exe = build / "tb_edge"
    print(f"[run] {exe}")
    r = subprocess.run(
        ["bash", "-c", f"ulimit -s unlimited 2>/dev/null; exec {exe}"],
        env=env, cwd=build)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
