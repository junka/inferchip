# Stage 2b — SRAM feeder and the end-to-end tile

The block that turns the array from a toy into a compute unit, and the block
that exposes where the real bottleneck is.

```
rtl/tile_sram.sv    S banks x K_BLOCK, skew-by-address feeder
rtl/array_tile.sv   feeder + array, one tile end to end
sim/test_array_tile.py  6 tests
```

Run: `make sim-tile` (S=8, K_BLOCK=16). Verified at S=4/8/16, K_BLOCK=8/16/32/64.

---

## 1. The idea: skew by address, not by delay

The array needs, at cycle *t*, row *r* to receive `A[r][t−r]`. The obvious
implementation delays row *r* by *r* cycles with shift registers. **Don't.**

Instead: **bank *r* simply reads address `t − r`.** The skew lives in the address
arithmetic — one subtractor per bank — instead of *S* shift registers of depth
*S*. While the address is outside `[0, K)` the bank emits zero, which is exactly
the boundary padding the array expects.

| Approach | Cost per bank | Verdict |
|---|---|---|
| Delay line | S-deep shift register | ✗ S× more state |
| **Address skew** | **one subtractor + range check** | **✓ chosen** |

Banking is forced by bandwidth: the array consumes S A-values **and** S B-values
every cycle, so a flat memory would need 2S read ports. One byte-wide bank per
row/column gives exactly 2S reads per cycle with single-port banks.

## 2. The bug this block found: a combinational loop

The first version wrote:

```systemverilog
assign active = en && (t_cycle < total);   // in tile_sram
assign en     = busy;                       // in array_tile, busy == active
```

`en → busy → en` is a loop, and in simulation it evaluated to **X**. The feeder
never ran and `done` never asserted. The fix is one register:

```systemverilog
reg running;
always @(posedge clk)
    if (start) begin running <= 1; t_cycle <= 0; end
    else if (running) begin
        if (t_cycle + 1 >= TOTAL) running <= 0;
        t_cycle <= t_cycle + 1;
    end
assign active = running;
```

**Lesson worth keeping:** any "run while busy" handshake between two modules
must be broken by a register. This class of bug is invisible in a Python model
and produces X-propagation rather than a wrong number, which is at least loud.

## 3. Verification

| Test | Proves |
|---|---|
| `test_single_tile_from_sram` | load → run → **bit-exact** result, no software skew |
| `test_identity_through_sram` | C = A·I through the full path |
| `test_stream_duration_matches_contract` | feeder streams exactly **K + 2S − 1** cycles |
| `test_control_overhead_is_constant` | `done` latency constant, so per-tile accounting cannot drift |
| `test_load_cost_dominates` | load ≫ compute (the point of the block) |
| `test_back_to_back_tiles_through_sram` | no leakage between tiles |

The bit-exact test is the one that matters: if the address skew were wrong by
one, the array would still produce *a* number, just not the right one. Only an
exact comparison catches it.

## 4. The finding: the feeder is the bottleneck

A byte-wide load port takes **2·S·K** cycles to fill a tile, against
**K + 2S − 1** cycles to compute it:

| S | K_BLOCK | load cycles | compute cycles | ratio | refill B/cycle needed |
|---|---|---|---|---|---|
| 8 | 16 | 256 | 31 | 8× | 8 |
| 8 | 256 | 4,096 | 271 | 15× | 15 |
| 128 | 256 | 65,536 | 511 | **128×** | 128 |
| 128 | 512 | 131,072 | 767 | **171×** | 171 |
| 128 | 4096 | 1,048,576 | 4,351 | 241× | 241 |

Two distinct bandwidth requirements, both **O(S)**:

1. **Read ports during compute**: `2·S` bytes/cycle per array (S A + S B).
   At S=128 that is **256 B/cycle per array**.
2. **Refill bandwidth** between tiles: tends to `2·S` B/cycle as K grows.

At S=128 with 20 arrays: **5 KB/cycle** from L2 — about **7.7 TB/s at 1.5 GHz**.

> **This is the real constraint on the chip, and it is not the MACs.** A
> 128×128 INT8 array is ~16k MACs; feeding it needs a 256-bit path from SRAM
> running flat out. Twenty of them need an L2 with main-memory-class bandwidth.
> This is exactly the `sram_stall` term in `model/cycles.py`, now with an RTL
> number behind it.

## 5. Consequences for the architecture

| Implication | Action |
|---|---|
| Local SRAM bandwidth is the binding constraint | budget SRAM ports before MACs |
| A byte-wide load port is unusable at S=128 | wide DMA per array, K-blocked |
| Feed scales with S, compute with S² | larger arrays are *relatively* easier to feed |
| L2 must sustain ~5 KB/cycle for 20 arrays | this, not DRAM, sizes the on-die network |

That last line reframes the SRAM story: `docs/cost.md` sized L2 by *capacity*
(64 MB, 5% of die). Capacity was never the hard part — **bandwidth is**. A 64 MB
SRAM with 5 KB/cycle of read bandwidth is a much harder block than a 64 MB SRAM
with 512 B/cycle, and the area/power model does not yet charge for it.

## 6. What is missing (addressed in stage 2c → `docs/rtl-dma.md`)

| Missing | Why it matters |
|---|---|
| ~~Wide DMA~~ | **done** in `docs/rtl-dma.md` (2S× faster fill) |
| ~~Double buffering~~ | **done** in `docs/rtl-dma.md` (fill hidden) |
| Multi-K-block accumulation | one tile here is one K-block only |
| Output drain to memory | results currently read combinationally |
| S = 128 under Verilator | Icarus cannot simulate the real size |

## 7. Correction to the stage-1 model (small, but worth recording)

`test_stream_duration_matches_contract` measures **busy cycles** = K + 2S − 1
and asserts `done` arrives 0–3 cycles later (control registers). The first
version of this test compared `done` directly to K + 2S − 1 and failed by 2.
The cycle model charges stream time, not control latency, so the model was
right and the test was measuring the wrong interval. Both numbers are now
asserted separately, and `test_control_overhead_is_constant` guarantees the
control cost does not grow with tile size.
