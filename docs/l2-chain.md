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

`make sim-chain` covers four; the matrix was also checked at S=4/8/16-class
sizes, `N_ARR` 2/4, `LD_WAYS` 1/2, `N_KB` 1/3/4.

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

## 6. Where this leaves the chain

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
