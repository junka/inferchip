#!/usr/bin/env python3
"""Sweep SRAM demand/port ratios and check the cycle model's `sram_stall` term.

The claim being tested is the one model/cycles.py charges:

    sram_ratio        = DEMAND_BYTES / PORT_BYTES
    sram_stall_cycles = padded_cycles * (sram_ratio - 1)

The ratio is *fractional*, and that is the point of the non-integral case in
the sweep. A credit port delivers PORT_BYTES every clock continuously, so a
stream of steps settles at DEMAND/PORT on average: at 96/64 two steps take
three clocks. An earlier version of this sweep asserted ceil(DEMAND/PORT) = 2
clocks per step and the model was changed to match -- a conclusion drawn from
a port that refilled while idle and therefore handed out a free first burst.
Both were wrong together. 96/64 is in the sweep to keep that from recurring.

Each configuration below is a separate iverilog+cocotb build, because the
parameters are elaborated into the DUT. tile_sram is the top module, so no
array is built and every run is a few thousand clocks.

    make sram-check
    python3 sim/run_sram_check.py            # same sweep
    SRAM_QUICK=1 python3 sim/run_sram_check.py   # one config only
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (demand, port, note). Demand 0 is the unlimited baseline every earlier
# measurement was taken under, so it must be part of the sweep: if it drifts,
# the stage-2 numbers are invalidated.
SWEEP = [
    (0, 64, "unlimited (historical behaviour)"),
    (64, 64, "demand == port: no stall expected"),
    (192, 64, "3:1, the S=64 int8 case"),
    (96, 64, "1.5:1 -> 1.5 clocks/step amortised, not 2"),
    (192, 192, "demand == port again, wider"),
    (256, 64, "4:1, one step per four clocks"),
]

QUICK = [(192, 64, "3:1")]


def run_one(demand: int, port: int, note: str) -> bool:
    print(f"\n=== DEMAND={demand} PORT={port}  ({note}) ===")
    env = dict(os.environ)
    env.update({
        "TOP": "tile_sram",
        "TEST_MODULE": "test_sram_port",
        "ARRAY_S": os.environ.get("ARRAY_S", "8"),
        "K_BLOCK": os.environ.get("K_BLOCK", "16"),
        "N_KB": os.environ.get("N_KB", "1"),
        "DEMAND_BYTES": str(demand),
        "PORT_BYTES": str(port),
    })
    r = subprocess.run(
        [sys.executable, str(ROOT / "sim" / "run_sim.py")],
        env=env, cwd=ROOT)
    return r.returncode == 0


def main() -> int:
    sweep = QUICK if os.environ.get("SRAM_QUICK") else SWEEP
    results = [(d, p, n, run_one(d, p, n)) for d, p, n in sweep]

    print("\n" + "=" * 76)
    print(f"{'DEMAND':>7} {'PORT':>6} {'RATIO':>7}  RESULT   NOTE")
    for d, p, n, ok in results:
        # The rate a *stream* settles at: bytes demanded per byte delivered.
        # Fractional on purpose -- 96/64 = 1.5 clocks per step, not 2.
        ratio = "1.00" if d <= 0 or p <= 0 else f"{d / p:.2f}"
        print(f"{d:>7} {p:>6} {ratio:>7}  {'PASS' if ok else 'FAIL':<7}  {n}")
    bad = [r for r in results if not r[3]]
    print("=" * 76)
    if bad:
        print(f"{len(bad)} configuration(s) FAILED")
        return 1
    print(f"all {len(results)} configurations passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
