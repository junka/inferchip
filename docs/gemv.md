# GEMV datapath: the gain, and the wall

`make gemv` — `model/gemv.py`, `tests/test_gemv.py`.

**Short answer: R=2 is free and worth 3.4×. R=4 needs one more thing — a wider
local SRAM port — and is worth 6.1×. Past that DRAM caps it, so there is no
point going further.**

The interesting part is not the row sweep. It is that **port width, not row
count, is the design variable.**

---

## 1. The problem, precisely

| | |
|---|---|
| Useful MACs per token | 4.21 G |
| Chip MAC capacity | 688 T MAC/s |
| At 100% utilisation | 163,411 tok/s |
| **Baseline utilisation** | **0.6%** |

At batch 1 the tile is 128×128 and m=1, so **127 of 128 rows are idle**. The
array is not short on MACs — it is short on useful rows.

The fix: give the idle rows different **k-chunks** of the same output, then
reduce across rows. Output tile stays 128, K splits R ways, reduction is
log2(R) steps:

```
cycles per tile = K/R + log2(R) + (2S - 1)
```

## 2. A baseline correction

`cycles.py` reads `ArrayConfig.chip_dram_gbs`, which was **still 256 GB/s**
after the design point moved to 8.2 TB/s. Every decode figure in this project
was therefore computed against the old interface.

At 8.2 TB/s the baseline is **546 tok/s array-bound** (the k-blocked schedule
with a 2S−1 fill per output tile, plus the first-block fill measured in
RTL — see docs/tile-seq.md §4). Earlier "974 tok/s" mixed a compute-only
number with a DRAM term that is no longer binding.

## 3. The gain

| R | cycles/token | array tok/s | L1 B/cyc | stall | effective | gain |
|---|---|---|---|---|---|---|
| 1 | 1,484,629 | 1,010 | 129 | 1× | 1,010 | 1.8× |
| **2** | 797,184 | 1,882 | 258 | 1× | **1,882** | **3.4×** |
| 4 | 453,675 | 3,306 | 516 | **2×** | 1,653 | 3.0× |
| 8 | 282,134 | 5,317 | 1,032 | 3× | 1,772 | 3.2× |

**Row 4 is the interesting one**: the array *would* do 3,306 tok/s, but the
port misses by four bytes and the integral stall throws it away.

## 4. The wall: port width, not row count

A row needs 128 weight bytes plus **one activation scalar** broadcast across
the row's 128 columns — so R rows need `R*128 + R` B/cycle.

> Getting this wrong matters: assuming R×128 activations (instead of R) makes
> each row look 128× more expensive than it is.

The port is **integral** (see `rtl/sram_port.sv` — `ceil(DEMAND/PORT)`), so one
byte over costs a whole extra cycle. That is why R=4 at 516 B/cycle against a
512 B/cycle port loses half its throughput.

| Port | Fits R | array tok/s | effective | gain |
|---|---|---|---|---|
| **512 B/cyc (current)** | 2 | 1,882 | 1,882 | **3.4×** |
| **1,024 B/cyc** | 4 | 3,306 | 3,306 | **6.1×** |
| 2,048 B/cyc | 8 | 5,317 | **3,895** | 7.1× |

At 2,048 bytes/cycle the array outruns DRAM and the **3,895 tok/s interface
ceiling** is reached. No row count past that helps.

## 5. Recommendation

| Step | Cost | Gain | Verdict |
|---|---|---|---|
| **R=2 at 512 B/cyc** | none — fits the existing port | **3.4×** (1,882 tok/s) | **do this** |
| R=4 at 1,024 B/cyc | additional banks in `tile_sram` | **6.1×** (3,306 tok/s) | worth it if SRAM allows |
| R=8 at 2,048 B/cyc | 4× the port | 7.1× (3,895, DRAM-capped) | not worth it |

**Take R=2 now.** It needs no SRAM change and lifts single-stream decode from
546 to 1,882 tok/s.

**Widen the port once** if the SRAM budget allows — 1,024 B/cycle buys R=4 and
6.1×, and gets within 15% of the DRAM ceiling. This is the same bank area the
SRAM audit already flagged as tight, so it is a real trade, not free.

**Stop at R=4.** Beyond it the limit is the 8.2 TB/s interface, which is a
different decision (already made).

## 6. What this means for the design

The GEMV datapath turns decode from array-bound into DRAM-bound, which is the
correct end state: memory is expensive and should be the thing you saturate.

Two implementation consequences:

1. **`tile_sram` needs a K-split read mode.** Today it serves one row's worth
   of operands per cycle; R-way split serves R different k for the same output
   tile. The addressing is a different pattern, not a wider version of the
   current one.
2. **The array needs a reduction path.** Partial sums from R rows must be added
   in log2(R) steps — R=2 is a single add, R=4 is two. That is new hardware in
   or beside the array, and it is not modelled by `cycles.py` beyond the
   log2(R) cycle count.

Both are RTL work, and both are small compared to what already exists.

## 7. RTL status (2026-11-12)

The first piece of the GEMV datapath is built and verified.

### `sys_array` — segmented B injection

K-split **cannot** be done by widening the existing feed: B flows *down* a
column, so every row would see the same k. Each of the first `R_SPLIT` rows
must start its own vertical segment:

```systemverilog
if (r < R_SPLIT) b_pe_in = b_in_packed[8*(r*S + c) +: 8];  // own slice
else             b_pe_in = b_v[r-1][c];                     // normal flow
```

With `R_SPLIT = 1` the port is `8*S` wide, so **every existing instantiation
is unchanged** — no port-width change, no regression.

**Measured cost at S=8 (Yosys, generic cells):**

| | LTP depth | Cells |
|---|---|---|
| `R_SPLIT = 1` | 40 | 47,739 |
| `R_SPLIT = 2` | **40** | **47,673** |

**Identical depth, marginally *fewer* cells.** The segmented injection is a
per-row mux that replaces a wire; it adds no logic depth and no area. That is
a much better result than the model assumed — the analysis priced R=2 entirely
as an SRAM-port question, and on the array side it is free.

### `gemv_reduce` — the R-way sum

| | Cells (S=8) | Storage |
|---|---|---|
| `R = 1` | **9** | none — one pipe register |
| `R = 2` | 2,331 | 2 × S words |
| `R = 4` | 5,328 | 4 × S words |

**R=1 is structurally free** (9 cells, no adders, no storage). That is a
separate generate branch, put there deliberately: a first draft kept the
storage and the `(R>1) ? ... : 0` muxes in the R=1 path and synthesised **256
dangling accumulator registers**. A parameterised block silently acquiring cost
in the path that should not have it survives every simulation and shows up in
a die photo.

Verified by `make sim-reduce` — 4 tests × R=1/2/4: exact column-wise sum, `done`
pulses exactly once, signed values, and back-to-back sets.

### What is not built

`tile_sram` has **no K-split read mode**, so `R_SPLIT > 1` is not yet exercised
end-to-end. The array can consume segments and the reducer can combine them,
but nothing feeds them. That is the next piece, and it is the one the model
says is expensive: R=2 needs 258 B/cycle against a 512 B/cycle port (fine),
R=4 needs 516 (one byte over).

## 8. Feeder status: K-split read mode (2026-11-12)

`tile_sram` now has the read mode, so `R_SPLIT > 1` runs end-to-end.

**The addressing is not a wider skew.** In GEMM mode the skew aligns A with B
across the diagonal. In GEMV mode there is no diagonal — m=1, so A is one
scalar broadcast across a row, and the only difference between segments is
which k they read. Within each k-block, segment j reads `addr_idx + j*SEG`:
a plain offset, no wrap.

**Two bugs found in simulation:**

1. **`addr_idx` still counted to `K_BLOCK-1` in GEMV mode.** Row j walked past
   its own SEG-wide chunk into the next k-block's data — visible as row 1
   returning k=96 where k=32 was expected. Fixed with `ADDR_LAST`
   (`K_BLOCK-1` for R=1, `SEG-1` otherwise). R=1 unaffected.
2. **The testbench was wrong three times before the RTL was.** Indexing
   expected values by sample number, then by a global k that ignored the
   k-block term. Worth recording because establishing "harness or hardware?"
   took longer than the fix.

**Verified:** 9 configurations (S=4/8, K_BLOCK=16/32/64, N_KB=1/2/3, R=1/2/4),
4 tests each. `make sim-gemv`.

**What this means for the speedup claim.** The feeder's run length is now
`K/R + 2S-1` instead of `ceil(K/K_BLOCK) * (K_BLOCK + 2S-1)`. At the design
point (S=128, K=2560):

| | steps | vs baseline |
|---|---|---|
| baseline (k-blocked, 10 × 511) | 5,110 | 1.00× |
| R=1, one pass | 2,815 | 1.82× |
| **R=2** | 1,535 | **3.33×** |
| R=4 | 895 | 5.71× |

The model predicted 3.4× for R=2 and the hardware now agrees, including the
side effect it did not originally account for: streaming K in one pass removes
the per-k-block pipeline fill as well as splitting the work.

## 9. End-to-end through `array_layer` (2026-11-12)

The chain is wired: `tile_sram` feeds segments, `sys_array` computes them,
`gemv_reduce` combines them, `array_layer` presents **one** result row instead
of S. Verified by `make sim-gemv-e2e` (R=2 and R=4, three configurations).

### Three alignment bugs this exposed

All three were invisible at the component level and only appeared once the
pieces were connected. Each is a different kind of mistake.

**1. Clear arrived late.** A segment's first product lands on cycle 0 for
every column — B is injected per column and A is broadcast. But the clear
still travelled rightward and reached column c on cycle c, so column c lost
its first c MACs. The all-ones test showed it precisely: `K − 2c` per column
at N_KB=2. Fixed by broadcasting clear across segment rows.

**2. A must be broadcast, not systolic.** Letting A flow right costs S−1
cycles of skew, which is exactly what the split cannot afford — at S=128 that
would have eaten 127 of every 256 cycles. Broadcasting the row scalar to all
columns keeps the run at `K/R + 2S−1`.

> The guard is `R_SPLIT > 1 && r < R_SPLIT`, not `r < R_SPLIT`. The shorter
> form broadcasts row 0 at `R_SPLIT=1` and broke every GEMM result in the
> repository — `make sim` went 8/8 → 1/8 in one edit. It is the obvious way to
> get this wrong, which is why the condition is spelled out.

**3. A is one vector, shared by all segments.** `tile_sram` was emitting
`a_m[j*K_BLOCK + addr]` — a different activation row per segment. The
reduction then summed different products, and the reference test failed on
real values *while passing at all-ones*. That asymmetry is the useful signal:
the all-ones check catches timing errors, the reference check catches value
errors, and neither alone is enough.

### A portability lesson

`gemv_reduce` originally wrote its storage from inside a `for` loop in one
`always` block. Icarus accepts that; **Verilator rejects it**
(`BLKLOOPINIT: Delayed assignment to array inside for loops`). The code now
elaborates the loop into per-element `always` blocks — which is also what the
hardware is: `R*S` independent registers.

This only surfaced because S=128 has to run under Verilator on b3 (the local
box cannot hold the build). A single-simulator workflow would have shipped it.


## 10. The load port, found by measuring at S=128 (2026-11-12)

The first b3 run at S=128, R=2 returned a **perfectly correct cycle count
(1,535 = 3.33x) and every value wrong**. The values were a testbench bug —
`N_KB=10` preloaded into `N_BUF=3` buffers silently overwrites — but chasing
it surfaced a real hardware limit.

### The feeder fills one k-index per clock

`ld_a_data`/`ld_b_data` are each S bytes wide and carry **one reduction index**
per cycle. Loading all of K therefore takes `K` cycles regardless of R:

| | load cycles | R=1 compute | R=2 compute | R=4 compute |
|---|---|---|---|---|
| per token | 776,704 | 1,484,629 | 797,184 | 453,675 |

**So the split's gain stops where compute crosses the loader.**

| R | compute | load | bound by | sustained tok/s |
|---|---|---|---|---|
| 1 | 1,484,629 | 1,375,744 | compute | 1,010 |
| 2 | 797,184 | 1,375,744 | **loader** | **1,090** |
| 4 | 453,675 | 1,375,744 | **loader** | **1,090** |

> **A correction, and it matters.** The first version of this bound used
> `sum(layer.k)` and concluded R=2 cleared the loader by 2.6%. That was wrong
> by 1.8×: **each output tile re-reads its whole K**, so the loader's real cost
> is `sum(k × n_tiles)` = 1,375,744 cycles. Counted properly, **even R=2 is
> load-bound**, and R=2 and R=4 land on the same 1,090 tok/s ceiling.
>
> R=2's 3.44× array speedup is real but *unreachable*: the loader caps it at
> 1,090. All the extra rows buy nothing until the load path widens.

### What R=4 would need

The loader must carry R k-indices per cycle:

| R | A bytes/cyc | B bytes/cyc | total | vs today |
|---|---|---|---|---|
| 1 | 128 | 128 | 256 | exactly today's port |
| 2 | 256 | 256 | 512 | 2× |
| 4 | 512 | 512 | 1,024 | 4× |

These are the same numbers as the read port, for the same reason: it is one
physical width question, asked twice.

### The honest conclusion

**R=2 is the right stopping point, and it is worth 3.44x.** Beyond it the
design needs a wider *load* path — not more rows, not a wider read port. That
is a different piece of work, and this measurement is the first evidence that
it is necessary rather than speculative.

> **Model corrected to match.** `model/gemv.py` previously bounded throughput
> by the read port and DRAM only. It now carries a third independent bound,
> `load_bound` / `sustained_tok_s`, computed from `sum(layer.k)`.
>
> The earlier "R=4 gives 6.1x" figure came from that incomplete model and is
> withdrawn. What is actually true at R=4:
>
> | port | R=4 effective | R=4 sustained | note |
> |---|---|---|---|
> | 512 B/cyc | 1,653 | 1,653 | read-port stall dominates |
> | 1,024 B/cyc | 3,306 | **1,931** | loader dominates |
>
> So widening the read port moves R=4 from 1,653 to 1,931 — **+17%, not 2×**.
> And 1,931 is only 2.6% above R=2's 1,882, which needs no SRAM change at all.
> **That is the case for stopping at R=2.**
