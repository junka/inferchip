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

from cocotb_tools.runner import get_results, get_runner  # noqa: E402


def main() -> int:
    side = int(os.environ.get("ARRAY_S", "8"))
    sim = os.environ.get("SIM", "icarus")

    sources = [str(ROOT / "rtl/mac_pe.sv"), str(ROOT / "rtl/sys_array.sv"),
               str(ROOT / "rtl/tile_sram.sv"), str(ROOT / "rtl/array_tile.sv"),
               str(ROOT / "rtl/array_layer.sv"), str(ROOT / "rtl/acc_drain.sv"),
               str(ROOT / "rtl/sram_port.sv"),
               str(ROOT / "rtl/gemv_reduce.sv"),
               str(ROOT / "rtl/a_broadcast.sv"),
               str(ROOT / "rtl/multi_array.sv"),
               str(ROOT / "rtl/l2_loader.sv"),
               str(ROOT / "rtl/l2_chain.sv"),
               str(ROOT / "rtl/tile_seq.sv"),
               str(ROOT / "rtl/l2_cache.sv"),
               str(ROOT / "rtl/l2_chain_cached.sv"),
               str(ROOT / "rtl/fp4_pe.sv"),
               str(ROOT / "rtl/fp4_pe_block.sv"),
               str(ROOT / "rtl/fp4_array.sv"),
               str(ROOT / "rtl/fp4_layer.sv")]
    top = os.environ.get("TOP", "sys_array")
    kblock = int(os.environ.get("K_BLOCK", "16"))
    build_dir = ROOT / "sim" / "build" / f"{top}_s{side}"
    build_dir.mkdir(parents=True, exist_ok=True)

    runner = get_runner(sim)
    # fp4_pe is a single PE: it has W_ACC but no S, so the array-wide default
    # would be an elaboration error rather than a harmless extra parameter.
    params = {} if top in ("fp4_pe", "fp4_pe_block") else {"S": side}
    if top in ("fp4_array", "fp4_layer"):
        params["F_BITS"] = int(os.environ.get("F_BITS", "12"))
        # R_SPLIT has to reach both, or the bench drives a GEMV against a GEMM
        # DUT -- the same class of harness gap that made fp4_layer look 2x off.
        params["R_SPLIT"] = int(os.environ.get("R_SPLIT", "1"))
    if top == "fp4_layer":
        # K_BLOCK/N_KB were NOT passed here at first, so the DUT elaborated with
        # tile_sram's defaults (K_BLOCK=64, N_KB=4) while the bench loaded a
        # 16-element block. The feeder then streamed 263 steps instead of 23 and
        # every result came out at ~2x. A harness gap that reads exactly like an
        # RTL doubling bug.
        params["K_BLOCK"] = kblock
        params["N_KB"] = int(os.environ.get("N_KB", "1"))
        params["M_BLOCK"] = int(os.environ.get("M_BLOCK", "4"))
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
        params["DATA_W"] = int(os.environ.get("DATA_W", "4"))
    if top not in ("tile_sram", "a_broadcast", "l2_loader", "l2_cache", "l2_chain_cached"):
        params["W_ACC"] = 32
    if top in ("array_tile", "array_layer", "tile_sram", "multi_array"):
        params["K_BLOCK"] = kblock
    if top == "array_layer":
        params["N_KB"] = int(os.environ.get("N_KB", "3"))
        params["R_SPLIT"] = int(os.environ.get("R_SPLIT", "1"))
    if top == "tile_sram":
        params["DATA_W"] = int(os.environ.get("DATA_W", "8"))
        params["N_KB"] = int(os.environ.get("N_KB", "1"))
        params["DEMAND_BYTES"] = int(os.environ.get("DEMAND_BYTES", "0"))
        params["PORT_BYTES"] = int(os.environ.get("PORT_BYTES", "64"))
    if top == "gemv_reduce":
        params["R"] = int(os.environ.get("R_SPLIT", "2"))
    # fp4_pe_block: F_BITS is the parameter that carries §4d's measurement into
    # hardware, so it has to be steerable from the environment -- otherwise the
    # bench reads F_BITS from its own env and compares against a DUT still at
    # the default, and a sweep reports a mismatch that is the harness's fault.
    if top == "fp4_pe_block":
        params["F_BITS"] = int(os.environ.get("F_BITS", "12"))
    if top == "fp4_layer":
        # K_BLOCK/N_KB were NOT passed here at first, so the DUT elaborated with
        # tile_sram's defaults (K_BLOCK=64, N_KB=4) while the bench loaded a
        # 16-element block. The feeder then streamed 263 steps instead of 23 and
        # every result came out at ~2x. A harness gap that reads exactly like an
        # RTL doubling bug.
        params["K_BLOCK"] = kblock
        params["N_KB"] = int(os.environ.get("N_KB", "1"))
        params["M_BLOCK"] = int(os.environ.get("M_BLOCK", "4"))
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
        params["DATA_W"] = int(os.environ.get("DATA_W", "4"))
    if top == "tile_sram":
        params["R_SPLIT"] = int(os.environ.get("R_SPLIT", "1"))
    if top in ("tile_sram", "array_layer"):
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
    if top == "tile_seq":
        params["K_BLOCK"] = kblock
        params["N_KB"] = int(os.environ.get("N_KB", "2"))
        params["N"] = int(os.environ.get("N_ARR", "2"))
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
        params["M"] = int(os.environ.get("LAYER_M", "8"))
        params["NN"] = int(os.environ.get("LAYER_N", "16"))
        params["K"] = int(os.environ.get("LAYER_K", "32"))
        # Element granularity: the bench compares element indices, not bytes.
        params["ABPV"] = 1
        params["BBPV"] = 1
        params["R_SPLIT"] = int(os.environ.get("R_SPLIT", "1"))
        params["ORDER"] = int(os.environ.get("ORDER", "0"))
        params["CACHED"] = int(os.environ.get("CACHED", "0"))
        params["LINES"] = int(os.environ.get("CACHE_LINES", "8"))
        params["QDEPTH"] = int(os.environ.get("QDEPTH", "4"))
        params["FAULT_FREEZE_B"] = int(os.environ.get("FAULT_FREEZE_B", "0"))
    if top == "l2_chain_cached":
        params["K_BLOCK"] = kblock
        params["N_KB"] = int(os.environ.get("N_KB", "2"))
        params["N"] = int(os.environ.get("N_ARR", "2"))
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
        params["R_SPLIT"] = int(os.environ.get("R_SPLIT", "1"))
        params["LINES"] = int(os.environ.get("CACHE_LINES", "8"))
    if top == "l2_cache":
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
        params["N"] = int(os.environ.get("N_ARR", "2"))
        params["LINES"] = int(os.environ.get("CACHE_LINES", "8"))
        params["FAULT_DROP_RESPONSE"] = int(
            os.environ.get("FAULT_DROP_RESPONSE", "0"))
        params["FAULT_DROP_REQ"] = int(os.environ.get("FAULT_DROP_REQ", "0"))
    if top == "l2_chain":
        params["K_BLOCK"] = kblock
        params["READY_CHECK"] = int(os.environ.get("READY_CHECK", "1"))
        params["N_KB"] = int(os.environ.get("N_KB", "3"))
        params["N"] = int(os.environ.get("N_ARR", "2"))
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
    if top == "l2_loader":
        params["K_BLOCK"] = kblock
        params["N_KB"] = int(os.environ.get("N_KB", "2"))
        params["N"] = int(os.environ.get("N_ARR", "2"))
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
    if top == "multi_array" or top == "l2_chain":
        params["N_KB"] = int(os.environ.get("N_KB", "2"))
        params["N"] = int(os.environ.get("N_ARR", "2"))
        params["R_SPLIT"] = int(os.environ.get("R_SPLIT", "1"))
        params["LD_WAYS"] = int(os.environ.get("LD_WAYS", "1"))
    if top == "a_broadcast":
        params["N"] = int(os.environ.get("N_ARR", "4"))
        params["LANES"] = int(os.environ.get("LD_WAYS", "1"))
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
                             "array_layer": "test_array_layer",
                             "tile_sram": "test_sram_port",
                             "array_layer": "test_array_layer",
                             "gemv_reduce": "test_gemv_reduce",
                             "a_broadcast": "test_a_broadcast",
                             "multi_array": "test_multi_array",
                             "l2_loader": "test_l2_loader",
                             "l2_chain": "test_l2_chain",
                             "tile_seq": "test_tile_seq",
                             "l2_cache": "test_l2_cache",
                             "l2_chain_cached": "test_l2_chain_cached"}.get(
                                 top, "test_sys_array"))
    # cocotb only turns failures into a non-zero exit under pytest; here the
    # runner returns normally even when a testcase failed, so a bare
    # `return 0` would report success for a failing simulation. Every caller
    # (the Makefile included) needs the real status.
    xml = runner.test(
        hdl_toplevel=top,
        test_module=module,
        build_dir=str(build_dir),
        test_dir=str(ROOT / "sim"),
        parameters=params,
        extra_env={"ARRAY_S": str(side), "K_BLOCK": str(kblock),
                   "N_KB": os.environ.get("N_KB", "3"),
                   "DEMAND_BYTES": os.environ.get("DEMAND_BYTES", "0"),
                   "PORT_BYTES": os.environ.get("PORT_BYTES", "64"),
                   "LD_WAYS": os.environ.get("LD_WAYS", "1"),
                   "N_ARR": os.environ.get("N_ARR", "4"),
                   "CACHE_LINES": os.environ.get("CACHE_LINES", "8"),
                   "PYTHONPATH": f"{USER_SITE}:{ROOT / 'sim'}:{ROOT}"},
    )
    try:
        _tests, failed = get_results(xml)
    except RuntimeError as exc:
        print(exc.args[0], file=sys.stderr)
        return 1
    if failed:
        print(f"{failed} testcase(s) failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
