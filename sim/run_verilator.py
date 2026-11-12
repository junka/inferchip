#!/usr/bin/env python3
"""Build and run the systolic-array testbench with Verilator (cocotb 2.x).

Why a separate runner: Icarus cannot scale past S ~= 32, and the real array is
S = 128. Verilator flattens and optimises the generate loops, so it gets through
sizes Icarus cannot.

Usage:
    python3 sim/run_verilator.py                    # sys_array, S = 16
    ARRAY_S=128 python3 sim/run_verilator.py        # the real size
    TOP=array_layer ARRAY_S=16 K_BLOCK=16 N_KB=3 \\
        python3 sim/run_verilator.py

Toolchain note: there is no system Verilator here, so a .deb is extracted to
/home/gwm/tools/verilator-deb and this runner points at it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERILATOR_ROOT = Path("/home/gwm/tools/verilator-deb/usr/share/verilator")
VERILATOR_BIN = Path("/home/gwm/tools/verilator-deb/usr/bin")
USER_SITE = Path.home() / ".local/lib/python3.12/site-packages"

os.environ["VERILATOR_ROOT"] = str(VERILATOR_ROOT)
os.environ["PATH"] = f"{VERILATOR_BIN}:" + os.environ.get("PATH", "")
os.environ["PYTHONPATH"] = f"{USER_SITE}:{ROOT}:" + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(USER_SITE))

from cocotb_tools.runner import get_runner  # noqa: E402


def main() -> int:
    side = int(os.environ.get("ARRAY_S", "16"))
    kblock = int(os.environ.get("K_BLOCK", "16"))
    n_kb = int(os.environ.get("N_KB", "3"))
    top = os.environ.get("TOP", "sys_array")

    sources = [
        str(ROOT / "rtl/mac_pe.sv"),
        str(ROOT / "rtl/sys_array.sv"),
        str(ROOT / "rtl/tile_sram.sv"),
        str(ROOT / "rtl/array_tile.sv"),
        str(ROOT / "rtl/array_layer.sv"),
        str(ROOT / "rtl/acc_drain.sv"),
    ]
    build_dir = ROOT / "sim" / "build" / f"vl_{top}_s{side}"
    build_dir.mkdir(parents=True, exist_ok=True)

    params = {"S": side, "W_ACC": 32}
    if top in ("array_tile", "array_layer"):
        params["K_BLOCK"] = kblock
    if top == "array_layer":
        params["N_KB"] = n_kb

    module = os.environ.get("TEST_MODULE", {
        "array_tile": "test_array_tile",
        "array_layer": "test_array_layer",
    }.get(top, "test_sys_array"))

    runner = get_runner("verilator")
    runner.build(
        sources=sources,
        hdl_toplevel=top,
        parameters=params,
        build_dir=str(build_dir),
        always=True,
        waves=False,
        build_args=["-Wno-fatal", "--timing"],
    )
    runner.test(
        hdl_toplevel=top,
        test_module=module,
        build_dir=str(build_dir),
        test_dir=str(ROOT / "sim"),
        parameters=params,
        extra_env={
            "ARRAY_S": str(side),
            "K_BLOCK": str(kblock),
            "N_KB": str(n_kb),
            "PYTHONPATH": f"{USER_SITE}:{ROOT / 'sim'}:{ROOT}",
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
