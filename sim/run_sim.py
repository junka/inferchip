#!/usr/bin/env python3
"""Build and run the systolic-array testbench with cocotb 2.x.

Kept as a script (not a Makefile) because the toolchain here is a locally
extracted iverilog with no system install, so paths must be set programmatically.

    python3 sim/run_sim.py              # S = 8
    ARRAY_S=16 python3 sim/run_sim.py   # larger array
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IVERILOG_ROOT = Path("/home/gwm/tools/iverilog-deb/usr")
USER_SITE = Path.home() / ".local/lib/python3.12/site-packages"

os.environ["PYTHONPATH"] = f"{USER_SITE}:{ROOT}:" + os.environ.get("PYTHONPATH", "")
os.environ["PATH"] = f"{IVERILOG_ROOT}/bin:" + os.environ.get("PATH", "")
os.environ["IVL_ROOT"] = "/home/gwm/tools/iverilog-deb/usr/lib/x86_64-linux-gnu/ivl"
sys.path.insert(0, str(USER_SITE))

from cocotb_tools.runner import get_runner  # noqa: E402


def main() -> int:
    side = int(os.environ.get("ARRAY_S", "8"))
    sim = os.environ.get("SIM", "icarus")

    sources = [str(ROOT / "rtl/mac_pe.sv"), str(ROOT / "rtl/sys_array.sv"),
               str(ROOT / "rtl/tile_sram.sv"), str(ROOT / "rtl/array_tile.sv"),
               str(ROOT / "rtl/array_layer.sv"), str(ROOT / "rtl/acc_drain.sv")]
    top = os.environ.get("TOP", "sys_array")
    kblock = int(os.environ.get("K_BLOCK", "16"))
    build_dir = ROOT / "sim" / "build" / f"{top}_s{side}"
    build_dir.mkdir(parents=True, exist_ok=True)

    runner = get_runner(sim)
    params = {"S": side, "W_ACC": 32}
    if top in ("array_tile", "array_layer"):
        params["K_BLOCK"] = kblock
    if top == "array_layer":
        params["N_KB"] = int(os.environ.get("N_KB", "3"))
    runner.build(
        sources=sources,
        hdl_toplevel=top,
        parameters=params,
        build_dir=str(build_dir),
        always=True,
        waves=False,
        build_args=["-g2012", "-B/home/gwm/tools/iverilog-deb/usr/lib/x86_64-linux-gnu/ivl",
                    "-DCOCOTB_ACTIVE"],
    )
    module = os.environ.get("TEST_MODULE",
                            {"array_tile": "test_array_tile",
                             "array_layer": "test_array_layer"}.get(
                                 top, "test_sys_array"))
    runner.test(
        hdl_toplevel=top,
        test_module=module,
        build_dir=str(build_dir),
        test_dir=str(ROOT / "sim"),
        parameters=params,
        extra_env={"ARRAY_S": str(side), "K_BLOCK": str(kblock),
                   "N_KB": os.environ.get("N_KB", "3"),
                   "PYTHONPATH": f"{USER_SITE}:{ROOT / 'sim'}:{ROOT}"},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
