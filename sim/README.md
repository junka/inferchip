# sim/

RTL testbenches.

```bash
make sim                 # S=8, all 8 tests
ARRAY_S=16 make sim      # larger array
python3 sim/run_sim.py   # same thing
```

## Toolchain note

There is no system Verilog simulator on this machine and no sudo. The setup is:

- `iverilog` 12.0, extracted from the Ubuntu `.deb` into
  `/home/gwm/tools/iverilog-deb/usr/` (no root needed)
- `cocotb` 2.1 installed with `pip --user --break-system-packages`

`run_sim.py` sets `PATH` and the `-B` ivl library path, so no environment
setup is required. If iverilog is reinstalled elsewhere, update `IVERILOG_ROOT`
at the top of `run_sim.py`.

## Icarus limits

Icarus is slow past S ≈ 32 and has uneven unpacked-array port support, which is
why `sys_array` uses packed ports. The real S=128 array needs **Verilator**
(stage 2c).

## Files

| File | Purpose |
|---|---|
| `test_sys_array.py` | 8 cocotb tests: correctness, timing, clear wavefront |
| `run_sim.py` | build + run driver |
| `tb_probe.sv` | standalone timing probe, no cocotb; used to find the exact drain count |
| `tb_array.cpp` | Verilator C++ bench; scales to S=128 (cocotb cannot; see below) |
| `run_verilator_tb.py` | build + run the C++ bench locally |
| `run_on_b3.sh` | push to b3 and verify at S=128 (needs 60 GB+ to verilate) |

## Sizes

| S | Testbench | Notes |
|---|---|---|
| 2–16 | cocotb + Icarus | all tests |
| 32 | cocotb + Icarus | slow but works |
| 64 | Verilator C++ | ~6 GB to verilate |
| 128 | Verilator C++ **on b3** | >22.9 GB; OOMs a 30 GB box |

`cocotb 2.1` also requires Verilator >= 5.028 and only 5.020 is packaged, which
is why the C++ bench exists at all — it is not only a memory workaround. See
`docs/rtl-verilator.md`.
