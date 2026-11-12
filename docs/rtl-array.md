# Stage 2 — the systolic array RTL

The first piece of hardware. Small, exact, and verified bit-for-bit against the
golden model.

```
rtl/mac_pe.sv      one PE: int8×int8 → int32, output-stationary
rtl/sys_array.sv   S×S mesh, parameterised (S=2..16 verified)
sim/test_sys_array.py   cocotb testbench, 8 tests
sim/tb_probe.sv    standalone timing probe (debug aid)
sim/run_sim.py     build + run driver
```

Run: `make sim` (S=8) or `ARRAY_S=16 make sim`.

---

## 1. The scheduling contract

This is the interface the cycle model is written against, so it must be exact:

```
cycle 0          driver pulses `clear` into PE(0,0)
cycle t          driver presents
                   a_in[r] = A[r][t-r]      if 0 <= t-r < K, else 0
                   b_in[c] = B[t-c][c]      if 0 <= t-c < K, else 0
                 for t = 0 .. K+S-1
cycle K-1+r+c    PE(r,c) finishes its accumulation
```

A K-deep tile costs **K + S − 1 issue cycles**. Data and clear both advance one
diagonal per cycle.

## 2. The design decision that makes it cheap: a clear *wavefront*

The naive way to initialise accumulators is a broadcast `clear` pulse on cycle 0.
**That is wrong**, and the testbench catches it: PE(r,c) does not receive valid
data until cycle r+c, so a one-cycle broadcast leaves it accumulating on top of
the previous tile's residue.

The alternatives:

| Approach | Cost | Verdict |
|---|---|---|
| Broadcast pulse | wrong | ✗ |
| Per-PE idle counter | S² × log₂(S) flops | ✗ wasteful |
| Valid-bit stream | S² extra flops | ✗ |
| **Clear wavefront** | **1 flop per PE** | **✓ chosen** |

Each PE registers `clear_in` and passes it right **and** down, exactly like the
data. Because the clear wavefront advances one diagonal per cycle, it arrives at
PE(r,c) on cycle r+c — precisely the cycle its first real product (k=0) arrives.
**Every PE loads on its own first valid MAC, with no coordination.** Cycles
before r+c accumulate garbage, and the load overwrites it; cycles after the run
carry zeros, which add nothing.

This is the single most useful idea in the block: it turns an S²-coordination
problem into one flip-flop.

## 3. Verification

Eight tests, all passing at S = 2, 4, 8, 16:

| Test | What it proves |
|---|---|
| `test_identity` | C = A·I reproduces A |
| `test_random_k_equals_s` | bit-exact vs golden matmul |
| `test_random_long_k` | K = 4S, both boundary ramps |
| `test_extremes` | (−128)×(−128) = 16384, sign extension |
| `test_tile_latency_matches_cycle_model` | **issue = K+S−1, total = K+2S−1** |
| `test_back_to_back_tiles_are_isolated` | clear wavefront fully resets; this is the test that catches the broadcast bug |
| `test_zero_operands` | no spurious accumulation |
| `test_single_row_activation` | GEMV-in-a-GEMM: only row 0 nonzero ⇒ only row 0 of C |

The golden reference is computed independently in the testbench
(`ref_matmul`), not imported from `model/`, so a bug in the Python model cannot
mask itself.

## 4. Timing: what the RTL taught the model

The probe (`sim/tb_probe.sv`) showed the bottom-right PE finishes one cycle
later than my first estimate. Two distinct numbers matter:

| Quantity | Cycles | Meaning |
|---|---|---|
| **Issue** | K + S − 1 | data presentation window |
| **Serialized tile** | K + 2S − 1 | fill + compute + drain, no overlap |
| **Pipelined amortised** | K + S − 1 | tile i+1's fill overlaps tile i's drain |

`model/cycles.py` charges `padded_exec + (2S−1)` — **which equals the RTL's
serialized K + 2S − 1 exactly.** The model is right, and conservative: it does
not assume pipelining.

**That gap is a real optimisation opportunity**, and it is worth money only
where K is short:

| K | Serial | Pipelined | Saving |
|---|---|---|---|
| 128 (attention) | 511 | 255 | **50%** |
| 256 | 511 | 383 | 33% |
| 512 | 767 | 639 | 20% |
| 4096 | 4,351 | 4,223 | 3% |

So: **pipelining the tile stream is worth doing for attention, and nearly
pointless for the big linear layers.** That is a concrete, quantified reason to
keep the two tile configurations separate (K-block 128 vs 256) — which is
exactly what `docs/cycles.md` recommended from a different direction.

## 5. What is deliberately NOT here yet

| Missing | Why it matters | Next |
|---|---|---|
| SRAM + DMA feed | the real bottleneck is feed, not MACs | stage 2b |
| Output writeback / drain logic | currently read combinationally | stage 2b |
| Multicycle paths / retiming | array is one long combinational chain in `prod` | synthesis |
| Clock gating | power | stage 2c |
| FP8/FP4 datapath | only INT8 here | after INT8 is closed |
| S = 128 (the real size) | Icarus is too slow past ~S=32 | Verilator |

## 6. Findings that change earlier conclusions

1. **The clear wavefront requirement was invisible in the Python model.** Any
   accumulator-initialisation scheme that assumes a single-cycle broadcast is
   wrong; the hardware needs the wavefront or a per-PE counter.
2. **`model/cycles.py` is validated at the tile level.** Its pipeline term
   matches measured RTL cycles for the serialized case. The 82–90% utilisation
   numbers in `docs/cycles.md` rest on a timing contract that now has silicon-
   level evidence behind it.
3. **Pipelining is a 50% win for attention and a 3% win for linear layers.**
   Do not build a generic "pipeline everything" unit; build it for short-K.
