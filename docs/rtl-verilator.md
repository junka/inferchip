# Stage 3 — Verilator and the real array size

Icarus gives up past S ≈ 32; the real part is **S = 128**. This stage gets that
size to simulate, and validates the array at it.

```
sim/tb_array.cpp           standalone C++ testbench (no cocotb)
sim/run_verilator_tb.py    build + run driver
sim/run_verilator.py       cocotb/Verilator path (blocked, see §2)
```

Run: `make sim-vl` (S=8) or `make sim-vl-128` (the real size).

---

## 1. The toolchain problem, and why the workaround is better anyway

Two constraints stacked up:

1. There is no system Verilator, and no sudo. Solved the same way as Icarus: a
   Debian `.deb` extracted to `/home/gwm/tools/verilator-deb`, with a symlink
   `share/verilator/bin/verilator_bin → usr/bin/verilator_bin` because the perl
   wrapper looks for the binary under `VERILATOR_ROOT`.
2. **cocotb 2.1 requires Verilator ≥ 5.028** (it calls
   `VerilatedVpi::evalNeeded`, introduced in 5.028). The available package is
   **5.020**. Confirmed by grepping the installed headers: `evalNeeded` is absent.

Rather than chasing a newer Verilator, `tb_array.cpp` drives the DUT through the
Verilator **C++ API** directly. That removes the VPI/Python bridge entirely,
which is not a compromise — it is *faster*, and at S=128 the inner loop runs
millions of evaluations.

## 2. What this stage verified

All three array-level tests, at **S = 8, 16, 32, 64** locally and
**S = 128 on b3** (K=2S there — see §4b):

| Test | What it proves |
|---|---|
| identity | C = A·I reproduces A |
| random long K | bit-exact vs a reference computed in C++ |
| back-to-back | clear wavefront fully resets; no contamination |

The reference is implemented independently in the testbench, not imported from
`model/`, so a bug in the Python model cannot mask itself.

## 3. Two bugs found in the testbench (both from size assumptions)

### Bug 1 — packed operands assumed 64 bits

`a_in_packed` is `8·S` bits. At S ≤ 8 Verilator models it as a plain `uint64_t`;
above that it becomes `VlWide<n>`, which has no `operator=`, no `size()`, and
indexes by 32-bit word. The first attempt assigned a `uint64_t` and failed to
compile at S=16.

The fix is two overloads — one for the scalar port, one generic over the wide
type, with the word count from `sizeof(WideT)/4`:

```cpp
static void write_packed(uint64_t& port, const std::vector<int8_t>& v);
template <typename WideT>
static void write_packed(WideT& port, const std::vector<int8_t>& v);
```

### Bug 2 — stack overflow at S=64 (not a design bug)

The flattened model for 4,096 PEs exceeded the default 8 MB stack and the
process core-dumped with no diagnostic. The generated Verilator makefile already
wraps builds in `ulimit -s unlimited` for exactly this reason; the run needs the
same. The runner now does:

```python
subprocess.run(["bash", "-c", f"ulimit -s unlimited 2>/dev/null; exec {exe}"])
```

**Lesson: a core dump with no output at a power-of-two array size is almost
always the stack, not the logic.**

## 4. What this changes

| Claim from earlier stages | Status |
|---|---|
| array is bit-exact | **confirmed to S=128 — the real size** |
| issue = K + S − 1 | confirmed at every size tested |
| clear wavefront resets all PEs | confirmed to S=128 |
| Icarus is the blocker | confirmed; Verilator + 62 GB machine clears it |

It also makes the earlier stage-2 numbers considerably more credible: what was
tested at S=8 is 256× fewer PEs than S=128, and S=64 closes most of that gap
(64× → 4× per dimension).

## 4b. b3: building and running S=128 on a bigger machine

The local machine has 30 GB and Verilating S=128 reached 22.9 GB before being
stopped. **b3** (10.49.68.78, 62 GB RAM, 56 cores) was already in `~/.ssh/config`
and runs the same Ubuntu 24.04 / glibc 2.39 / g++ 13, so the extracted Verilator
runs there unchanged.

Setup (all one-time):

```bash
# 1. copy the extracted toolchain (same distro, so no glibc mismatch)
tar -C ~/tools -cf - verilator-deb | ssh b3 'tar -C ~/tools -xf -'
# 2. the perl wrapper needs the binary under VERILATOR_ROOT/bin
ssh b3 'ln -sf ~/tools/verilator-deb/usr/bin/verilator_bin \
             ~/tools/verilator-deb/usr/share/verilator/bin/verilator_bin'
# 3. copy RTL + bench, rewrite the two absolute paths for user wjj
tar -cf - rtl sim/tb_array.cpp sim/run_verilator_tb.py | ssh b3 'tar -C ~/infchip -xf -'
```

Results:

| | Local (30 GB) | b3 (62 GB) |
|---|---|---|
| Verilate S=128 | **OOM at 22.9 GB** | **completes** |
| Peak RSS during verilation | — | modest (~5 GB used) |
| Compile | — | ~10 min, 200+ parallel g++ |
| Binary size | — | 9.6 MB |

**Result on b3:**

```
sys_array Verilator testbench, S=128
  identity         ok
  random K=256     ok
  back-to-back     ok
PASS (0 failures)
```

So S=128 is **buildable and functionally verified**, and the blocker was purely
RAM. The real array size now has functional evidence, not an extrapolation.

### But the *simulation* is slow, and the bench had to shrink

At S=128 each simulated cycle evaluates 16,384 PEs. A full tile of K=4S=512
takes K + 2S − 1 = 767 cycles, i.e. ~12 M PE-evaluations per test — minutes
per test, and the first attempt ran several minutes without finishing.

The bench now uses **K = 2S** instead of 4S, which keeps wall-clock bounded
while still exercising the skew ramps and accumulation. That is a deliberate
trade: at the largest size we verify *correctness of a right-sized tile*, not
a long reduction. Long-K behaviour is covered at S≤64.

## 4c. S=128 on the local machine: a real boundary

On the 30 GB local machine, Verilating S=128 (16,384 PE instances) reached
**22.9 GB RSS** and was still running with 27 GB in use, heading for OOM. It was
stopped deliberately rather than let it thrash. b3 resolves this (§4b).

| S | PEs | Verilation memory | Status |
|---|---|---|---|
| 8 | 64 | < 1 GB | pass |
| 32 | 1,024 | ~2 GB | pass |
| **64** | **4,096** | **~6 GB** | **pass** |
| 128 | 16,384 | **> 23 GB, unbounded** | **stopped** |

This is not a design problem; it is the cost of *flattening* the array. Verilator
elaborates every PE as a separate C++ object, and the operand buses widen
linearly with S, so memory grows faster than the instance count.

**What to do instead** (in order of preference):

1. **Hierarchical verification.** Verify PE and one 8×8 sub-array exhaustively,
   then verify the *wiring* of the assembled array with a structural check
   (each PE sees the right neighbours) rather than a full functional sim. The
   scaling argument is: if PE is correct and the mesh wiring is correct, the
   array is correct — this is how real designs are signed off.
2. **`--converge-limit` / `--output-split`** to let Verilator spill while
   compiling, or a machine with more RAM.
3. **Behavioural model for S=128 timing**, with S≤64 as the functional reference.

Do not silently claim S=128 was verified functionally. It was verified up to
**S=64**, which is 16× more PEs than the earliest tests, and the claim should be
stated that way.

## 5. What is still not simulated at S=128

| Missing | Why it matters |
|---|---|
| `array_layer` at S=128 | the feeder holds 3 × S × K_BLOCK bytes = 3 × 32 KB × 3 buffers at KB=256; needs a bigger bench |
| Real timing | Verilator is functional, not a timing signoff |
| SRAM macros | the banks are behavioural arrays, not compiled SRAM |
| Synthesis | no area, no frequency, no power |

## 6. Next

1. **Hierarchical verification at S=128** (§4b option 1) — the honest path to a
   real-size claim.
2. Push `array_layer` to S=64 (the feeder has not been exercised above S=16).
3. Re-run `model/cycles.py` against measured RTL cycle counts at S=64.
4. Synthesis (Yosys) for one PE and one array tile: area and frequency.
