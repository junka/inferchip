#!/usr/bin/env python3
"""Build and run tb_gemv.cpp -- the GEMV check at real array size.

This bench is meant for b3: S=128 needs >22 GB to verilate and the local box
has ~30 GB total with almost none free. It works locally at small S.

    python3 sim/run_gemv_b3.py                      # S=8 smoke test
    ARRAY_S=128 K_BLOCK=256 N_KB=10 R_SPLIT=2 python3 sim/run_gemv_b3.py

Toolchain locations are discovered rather than hardcoded, because the same
script runs on two machines with different home directories.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_verilator() -> tuple[Path, Path]:
    """Return (bin_dir, share_dir), preferring a local extracted .deb."""
    home = Path.home()
    for base in (home / "tools" / "verilator-deb" / "usr",
                 Path("/home/gwm/tools/verilator-deb/usr")):
        binp = base / "bin" / "verilator"
        share = base / "share" / "verilator"
        if binp.exists() and share.exists():
            return binp.parent, share
    found = shutil.which("verilator")
    if found:
        env_root = os.environ.get("VERILATOR_ROOT")
        if env_root:
            return Path(found).parent, Path(env_root)
    raise SystemExit("verilator not found (looked in ~/tools and PATH)")


def main() -> int:
    side = int(os.environ.get("ARRAY_S", "8"))
    kb = int(os.environ.get("K_BLOCK", "256"))
    nk = int(os.environ.get("N_KB", "10"))
    rs = int(os.environ.get("R_SPLIT", "2"))
    lw = int(os.environ.get("LD_WAYS", "1"))

    vbin, vshare = find_verilator()
    build = ROOT / "sim" / f"obj_gemv_s{side}_k{kb}_n{nk}_r{rs}_w{lw}"
    build.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["VERILATOR_ROOT"] = str(vshare)
    env["PATH"] = f"{vbin}:" + env.get("PATH", "")

    sources = [
        str(ROOT / "rtl/mac_pe.sv"), str(ROOT / "rtl/sys_array.sv"),
        str(ROOT / "rtl/tile_sram.sv"), str(ROOT / "rtl/sram_port.sv"),
        str(ROOT / "rtl/acc_drain.sv"), str(ROOT / "rtl/gemv_reduce.sv"),
        str(ROOT / "rtl/array_layer.sv"), str(ROOT / "sim/tb_gemv.cpp"),
    ]
    cmd = [
        str(vbin / "verilator"), "--cc", "--exe", "--build",
        "-Wno-fatal", "-O3", "--top-module", "array_layer",
        f"-GS={side}", f"-GK_BLOCK={kb}", f"-GN_KB={nk}",
        f"-GR_SPLIT={rs}", f"-GLD_WAYS={lw}", "-GW_ACC=32",
        "-CFLAGS",
        f"-DP_S={side} -DP_K_BLOCK={kb} -DP_N_KB={nk} "
        f"-DP_R_SPLIT={rs} -DP_LD_WAYS={lw} -O2",
        "-Mdir", str(build), "-o", "tb_gemv", "--timing", *sources,
    ]
    print(f"[verilate] S={side} K_BLOCK={kb} N_KB={nk} R_SPLIT={rs} LD_WAYS={lw}")
    r = subprocess.run(cmd, env=env, cwd=build)
    if r.returncode != 0:
        return r.returncode

    exe = build / "tb_gemv"
    print(f"[run] {exe}")
    r = subprocess.run(
        ["bash", "-c", f"ulimit -s unlimited 2>/dev/null; exec {exe}"],
        env=env, cwd=build)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
