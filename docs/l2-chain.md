# The chain, in RTL

`make sim-chain` — `rtl/l2_chain.sv`, `sim/test_l2_chain.py`.

This is the first testbench where **nothing is hand-driven**. Every earlier
bench drove `ld_en`/`ld_k`/`ld_buf_sel` from Python; that verifies blocks and
says nothing about a chip, because in a chip the loader is a separate block with
its own memory latency and no Python exists to sequence it.

Now `l2_loader` is the only writer of the feeder's buffers, and memory is a
delayed model rather than an infinite source.

```
L2 (delayed model) --> l2_loader --> multi_array --> drain
                            ^             |
                            |  run_kb     |
                            |  rd_buf_mask|
                            +-------------+
                               kb_ready -->
```

## 1. What assembling it exposed

Three defects existed only in the combination. Each block was individually
correct and individually tested.

### The array had no way to know a buffer was incomplete

`tile_sram` had no "not loaded yet" input. Standalone that is harmless: the
bench fills the buffers before starting. In a chain, a loader that falls behind
does not slow the array down — **it lets the array read a half-filled buffer and
return a plausible wrong number**. Silent degradation is worse than slowness,
because nothing in the system notices.

`READY_CHECK` (default 0, so every earlier bench is bit-identical) adds
`kb_ready` and a `starve_cycles` counter. The counter matters as much as the
stall: without it, a load-starved reduction is indistinguishable from a fast one.

### The loader's write guard protected the wrong buffer

The rule is one sentence: *never write a buffer the feeder is reading right
now.* Two versions got it wrong, in opposite directions:

| version | expression | why it failed |
|---|---|---|
| v1 | `write_buf != read_buf` | under skew the feeder reads `{run_kb, run_kb-1}`, and `(run_kb+2) % 3 == (run_kb-1) % 3`. The guard permitted exactly the illegal write. |
| v2 | `(wr_kb - run_kb) < N_BUF` | fixes the alias but still only knows `run_kb`; cannot see that the skew is mid-drain. |

Both were the loader **deriving the feeder's read set from a signal that does
not contain it.** The skew phase is internal to `tile_sram`. So the feeder now
exports `rd_buf_mask`, and the guard compares against physical truth.

### Starting both blocks together deadlocks

The array must not stream before the first k-block is loaded. Holding `start`
until `load_done` serialises the whole reduction and makes triple buffering
pointless; holding it until `kb_ready[0]` is correct.

But `streaming` cannot be the array's `busy` flag either. `busy` is low while
the first block loads, so the loader would be told every buffer is free —
including the one the array is about to read the moment it starts. `streaming`
is therefore derived from the feeder's read mask.

## 2. A deadlock that was two correct modules

The first working version livelocked:

```
feeder wants buffer 1, it is not loaded, so it stalls
mask reports "buffer 1 is being read"
loader may not write buffer 1
buffer 1 never becomes ready
```

Each line is correct. The mask was reporting **"the buffer I would like to
read"** when the question is **"the buffer whose data is being consumed"**. A
buffer that is not ready has nothing to protect. Qualifying the mask by
`kb_ready` breaks the loop and keeps the protection that matters — a ready
buffer still being drained by the skew tail.

There is a second-order trap here: the readiness check must use the
**unqualified** mask. Using the exported one (which has `kb_ready` factored out)
makes `mask & ~kb_ready` identically zero, so the readiness test becomes a
constant "ready" and the array runs over unloaded buffers. That was a real bug
in this tree, and it produced the exact failure the mechanism exists to prevent.

## 3. What the tests actually prove

Three tests, and the second one is the point:

1. **Correct rows** through the full chain with a fast memory.
2. **A slow loader stalls instead of corrupting.** Same reduction, memory with
   6-cycle latency and gaps: the drained rows must be bit-identical. It also
   asserts `starve_cycles > 0` — without that, the test would pass even with
   back-pressure disabled, and would prove nothing.
3. **Starvation costs time.** The starved run must take longer.

Fault injection confirms the second test discriminates: with `READY_CHECK=0`
two of the three fail, including the *fast* one — even a fast memory has a
window between `start` and the first block landing.

Measured at S=4/K_BLOCK=16/N_KB=3: 1301 cycles fast, 2771 starved, identical
results.

## 4. Verified configurations

`make sim-chain` covers five; the matrix was also checked at S=4/8/16-class
sizes, `N_ARR` 2/4, `LD_WAYS` 1/2, `N_KB` 1/3/4, and `R_SPLIT` 1/2.

Two configurations are **skipped by design**, and both skips are self-documented
in the test rather than silently passing:

- `N_KB > N_BUF` with an idle feeder cannot reach `load_done`: with more blocks
  than buffers, loading later ones *requires* consuming earlier ones. That is a
  capacity fact, not a property of the loader, and `test_streams_every_group_in_order`
  covers it with a modelled consumer.
- `N_KB < 2` cannot starve: with a single block the array does not start until
  it is complete, so there is nothing to starve.

## 5. Harness bugs worth recording

Both produced green-looking failures that pointed at the RTL:

- **The memory model sampled the handshake one cycle late.** Reading
  `mem_ready` after `await Timer(1ns)` observes the *next* cycle's
  combinational value, so the model believed an accepted response was still
  pending and presented it again. Storage came out `[1,1,2,3,...]` instead of
  `[1,2,3,...]` — one k duplicated, every later k shifted. This cost three
  wrong RTL diagnoses before the harness was suspected; the tell was a
  *deterministic* wrong value that the fast and slow cases agreed on.
- **The payload loops were nested `(column, way)` instead of `(way, column)`.**
  Identical at `LD_WAYS=1`, where every group holds one index — so it looked
  correct for every earlier bench. At `LD_WAYS=2` it transposed the two halves
  of every group.

And one RTL experiment that failed and was reverted: registering the whole
write group `(ld_en, ld_k, ld_buf_sel, data)` "so they move together" cost half
the bandwidth — 0.49 groups/cycle — because a captured group is a cycle behind
the handshake. It appeared to fix the skew that was really the harness bug. The
throughput test caught it immediately.

## 6. GEMV through the chain: a hang, not a wrong number

`l2_chain` carried `R_SPLIT` from the day it was written and **it was never
exercised at that level**. Batch-1 decode is a GEMV, so that is the design
point's main workload going untested one layer above where it was verified.

Driving it exposed a real defect in `tile_sram`:

```systemverilog
wire needs_cur = (gk < N_KB * K_BLOCK);        // wrong at R_SPLIT > 1
```

In GEMV the array walks `N_KB*K_BLOCK/R_SPLIT` steps, because each step covers
`R_SPLIT` reduction indices across the segments. Checking against the unscaled
total left `needs_cur` true through the whole `2S-1` drain tail, where `kb_idx`
has already run past `N_KB-1` and names a k-block **that does not exist**.

The consequence is a hang, not a bad number, and it only appears with
back-pressure: the phantom block is never `kb_ready`, the read mask filters it
out as "nothing to protect", and the feeder waits for data nobody will load
while `active` stays high.

**Standalone GEMV benches could not have found it.** They load every buffer
before starting and never apply `kb_ready`, so the phantom block reads whatever
is in the buffer and the run completes with plausible values. The defect is a
property of the *pair*, which is the same lesson as the readiness deadlock in
§2.

The fix is one scaling term, and at `R_SPLIT=1` the two expressions are
identical, so no existing configuration changes.

Two harness consequences:

- the bench's reference had to learn both output shapes. GEMM produces `S x S`;
  GEMV produces **one** row, because K is split across the first R rows and the
  activation vector is broadcast, so all S columns are dot products against the
  same `A[mt*S]`. A GEMM-shaped reference passes GEMV only by accident if it
  samples row 0.
- a test asserting "every m-tile in GEMV gives the same answer" was written and
  then **deleted**: at batch 1 there is exactly one m-tile, so its predicate is
  vacuously true. A test that cannot fail is worse than no test.

`make sim-chain` and `make sim-tiles` now each include an `R_SPLIT=2` run.

### What GEMV does *not* support

The layer sequencer walks m-tiles, but GEMV produces one output row per tile —
the row at `mt*S`. With `M > S` it would therefore compute rows `0, S, 2S, ...`
and silently skip every row in between. That is not a bug in the broadcast; it
is a shape this mode does not implement, and batch-1 decode has exactly one
m-tile, so it does not arise there. It is a limit to fix before GEMV is used
for anything else, not a property to rely on.

## 7. The K-split, measured end to end

`R_SPLIT` and `LD_WAYS` were each verified in isolation. Running them together
in the chain gives the numbers the model has been predicting:

| R_SPLIT | LD_WAYS | cycles | starve | note |
|---|---|---|---|---|
| 1 | 1 | 147 | 0 | baseline |
| 1 | 2 | 131 | 0 | wider port only |
| 2 | 1 | 130 | **31** | split present, **cannot be fed** |
| **2** | **2** | **83** | 0 | **1.77x** |
| 4 | 2 | 74 | 15 | still load-bound |
| 4 | 4 | 51 | 0 | 2.88x |

**R=2 on a narrower port is barely better than not splitting at all** (130 vs
147), and `starve_cycles` says why: the array consumes a k-block in
`K_BLOCK/R` cycles while the loader still needs `K_BLOCK/LD_WAYS` to fill one.

The 1.77x is short of the 2.0x the k-loop alone would give, because the fixed
per-tile terms do not split:

```
2S-1 fill (15) + first-block fill (16) + drain (8) = 39
96 + 39 = 135   (measured 131)
48 + 39 =  87   (measured  83)
```

Both are about 4 cycles high, which is the sequencer handshake — a fixed cost
the tile model does not itemise. At the design point that fixed term is 2.4% of
a tile, so a layer sees close to the full 2x.

### At the layer level the gain is smaller, and for a measurable reason

The same comparison over a whole layer (M=8, N=16, **4 tiles**):

| | R=1 | R=2/W=2 | gain |
|---|---|---|---|
| one reduction (S=4, K_BLOCK=16, N_KB=2) | 59 | 35 | **1.69x** |
| that layer | 269 | 170 | **1.58x** |

`4 x 59 = 236` against a measured 269, and `4 x 35 = 140` against 170: the
inter-tile overhead is **~30 cycles at both R**. It is a fixed cost at the tile
boundary, so it is 12% of the R=1 layer and 18% of the R=2 one — the split
shortens the reduction and cannot shorten the boundary, so **a layer always
gains less than a single reduction does.**

That last point is the one to carry forward: **this 1.77x is the small-config
ratio.** The split's value grows with K relative to the fixed cost, so the
design point gets more of it, not less.

### The design point's real limit is the L2 PORT

RTL says the split needs a load port at least as wide as the split. At the
design point a 2-wide port per array is `2 x (128 + 128) = 512 B/cycle`, and
28 arrays want **14,336 B/cycle**. That is not a supply ceiling — the SRAM
audit's 10–16 TB/s is the arrays reading their *local* buffers, a different
number.

The constraint is the L2 port, and it is best expressed as **rate, not
traffic**, because weight bytes per token are fixed in R: at batch 1 there is
one m-tile, so each byte crosses L2→L1 once however the reduction is split.

| R | B/cycle | B/cyc/mm² | vs A100 L2 | |
|---|---|---|---|---|
| 1 | 1,920 | 106.7 | 76% | tight |
| 2 | 3,840 | 213.3 | 152% | **past a shipping L2** |
| 4 | 7,680 | 426.7 | 305% | far past |

> These doubled when the tile period was corrected from the serialised
> `k_block + 2S - 1` to the gapless `k_block` (see `docs/target.md` §6). The
> conclusion moves with them: **at int8 the split's ceiling is R=1**, not R=2.

So at int8 the split's ceiling is **R=1** — R=2 alone is 152% of a shipping
L2. Precision moves the same number: 4-bit weights halve the rate, so a split
is affordable only once the operands are narrower. **Precision and split depth
are coupled through the port**, which the option tables did not say.

**With the MX block exponent counted this is 80.8%, not 76.0%** — see
`docs/hbm4-design-point.md` §1e and `make fp4-l2`. The exponent is 0.25
bits/element and must be stored (it cannot be derived: `make fp4-exp-ded`
proves two blocks a power of two apart quantise to identical codes). 80.8% is
still under 100%, so R=2 remains buildable at 4-bit -- but it is not the same
headroom int8 R=1 has.


DRAM is not the wall — 8.2 TB/s is 5,467 B/cycle, above every row.

## 8. Where this leaves the chain

The contract from `docs/chain.md` — L1 → L2 → device memory → DMA → host — is
now real in RTL for the L2 → array segment. Still missing, in order:

| gap | why it matters |
|---|---|
| L2 itself | the loader's `mem_*` port is an abstract delayed model, not a cache |
| arbitration | decode and prefill share L2; nothing arbitrates yet |
| the host path | PCIe/CXL load, unchanged from `docs/chain.md` |
| multi-layer | one reduction per `start`; a layer is many tiles |

The last one is the next natural step: a tile sequencer above `l2_chain` that
walks a layer's output tiles, because that is where `model/cycles.py`'s tiling
assumptions meet RTL.
