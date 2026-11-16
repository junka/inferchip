# The two-level memory design

`make cache` — `model/cache_design.py`, `tests/test_cache_design.py`.

## 1. Neither level is a cache

This matters more than any number below, because "two-level cache" and
"two-level scratchpad" fail in completely different ways.

| | cache | scratchpad |
|---|---|---|
| addressing | hardware tag check | software-decided address |
| lookup | associative | none |
| miss | stalls by an unpredictable amount | does not exist |
| wrong decision | degrades slowly | is a stall with no recovery |
| sized by | hit rate | schedule |

**The design has no caches.** Both levels are scratchpads:

- `tile_sram` writes explicit buffers through the loader and reads them back at
  address `gk − j`. No tag, no replacement policy.
- `model/l2.py` computes traffic under software-chosen policies ("weights held
  across M-tiles", "activations resident between layers").

That is a deliberate trade. It makes the cycle model statically analysable —
which is why `cycles.py` can predict a real Verilator run to within one control
cycle — and it moves all the difficulty into the **scheduler**. With no tags,
an unpredictable access pattern is not a miss that hardware eventually fixes;
it is a stall.

The point of the two levels is not to be a hierarchy in the CPU sense. They do
two different jobs:

| Level | Capacity | Job | Hard number | Status |
|---|---|---|---|---|
| **L1** local SRAM | 192 KB/array (5.25 MB) | **bandwidth** — feed S×S MACs every cycle | 512 B/cycle/array, 10–16 TB/s | **built, verified** (`tile_sram` + `sram_port`) |
| **L2** shared SRAM | 64 MB (18 mm², 5.5%) | **latency hiding** — run DRAM ahead | 0.17–0.20 TB/s read demand | **model only, no RTL** |

Conflating them is the easy error. Sizing L2 by "what the arrays need" ignores
that L1 already does that; sizing L1 by "what hides DRAM latency" builds 64 MB
of the wrong thing.

## 2. Capacity is not what covers latency

The bandwidth-delay product is the number that decides how much buffer a hop
needs — not the bandwidth, and certainly not the capacity.

At 256 GB/s and 100 ns, keeping DRAM busy needs **25 KB in flight**.

| Hop | Latency | Rate | In flight needed | Have | Ratio |
|---|---|---|---|---|---|
| DRAM → L2 | 100 ns | 256 GB/s | 25 KB | 64 MB | 2,621× |
| L2 → local | 15 ns | 200 GB/s | 3 KB | 576 KB | 197× |

Both ratios are enormous, and that is a useful negative result: **the 64 MB L2
is not there to cover the delay.** It is there for reuse distance and prefetch
depth — holding a weight tile across M-tiles, keeping activations on-die
between fused layers. If you sized it by latency coverage alone you would build
25 KB and be wrong for a different reason.

## 3. The real risk: chunk time vs latency

What actually decides whether buffering is deep enough is how long one DRAM
chunk takes compared to the latency you are trying to hide.

At the current schedule (1560 chunks, 20 arrays, S=128, K_BLOCK=256):

| | |
|---|---|
| DRAM per chunk | **197 ns** |
| compute per chunk | 183 ns |
| bound by | **DRAM** |
| refills in flight at N_BUF=3 | 2 |
| latency budget | **394 ns** |

Sensitivity:

| DRAM latency | vs chunk | refills needed | verdict |
|---|---|---|---|
| 60 ns | 3.3× | 1 | one refill covers it |
| 100 ns | 2.0× | 1 | one refill covers it |
| 150 ns | 1.3× | 1 | one refill covers it |
| 200 ns | 1.0× | 2 | fine at N_BUF=3 |
| 300 ns | 0.7× | 2 | fine at N_BUF=3 |
| 400 ns | 0.5× | 3 | **EXPOSED — N_BUF would need to be 4** |

So the triple buffer is adequate for LPDDR5X at up to ~300 ns loaded latency,
and fails beyond 400 ns. That is a real design margin, not a guess — but it is
one DRAM generation away from being wrong.

> **Why 100 ns is the default, not 45 ns.** LPDDR5X's unloaded latency is
> ~45–60 ns. Under a random-access mix with refresh it is 100–150 ns. Using the
> optimistic figure is how memory systems get designed into a corner, so the
> tool defaults to the loaded number and prints the sensitivity.

## 4. The request shape caps reuse, whatever the capacity

The chain asks for A and B as **one fused pair**: a cycle presents
`(mem_base_a, mem_base_b, k)` and one response carries both operands. A fused
request is served from on-die storage only if **both** are already resident, so
its hit rate is bounded by the **product** of the individual rates — not their
average, and not the better one.

Measured with an exact LRU simulation (`operand_reuse`):

| shape | capacity | fused | A | B | A×B | split streams |
|---|---|---|---|---|---|---|
| decode b1 (M=1) | 16 | 0.0% | 50.0% | 0.0% | 0.0% | 25.0% |
| prefill 1k | 16 | 0.0% | 0.0% | 87.5% | 0.0% | 43.8% |
| prefill 4k | 16 | 0.0% | 0.0% | 96.9% | 0.0% | 48.4% |
| prefill 1k | 4096 | **43.8%** | 50.0% | 87.5% | 43.8% | 68.8% |
| prefill 4k | 4096 | **48.4%** | 50.0% | 96.9% | 48.4% | 73.4% |

Two things this shows that are easy to get wrong:

- **Above the working set, `fused` equals `A×B` exactly.** Capacity cannot fix
  a product, so no amount of L2 lifts it.
- **Below the working set it is 0%, not "somewhere in between"** — the product
  then needs room for *both* live sets simultaneously.

Splitting the operands into independent streams is worth roughly a third more
served requests at prefill, and it is a **loader/interface change, not a bigger
SRAM**. That reorders the L2 work: the interface comes before the banks.

`decode b1` has almost nothing to recover under either scheme, which is
consistent with `docs/tile-seq.md`: at batch 1 there is one m-tile, so there is
nothing to reuse.

## 5. What the model does not have

`grep -E 'sram_latency|l2_latency|mem_latency' model/` → **no matches.**

Neither level has a delay, a bank-conflict rate, or a prefetch depth. That is
coherent only while the schedule is fully static — and it means the model
cannot currently answer the question this document just asked: *is the prefetch
far enough ahead?* The N_BUF=3 analysis above is arithmetic on chunk times, not
a simulated prefetch pipeline.

Also missing:

- **L2 has no RTL *in the datapath*.** `rtl/l2_cache.sv` now exists and is
  simulated (`make sim-cache`, `docs/l2-cache.md`), but it is a **measurement
  block**, not the design: it has tags and eviction, which the two levels are
  explicitly not supposed to have. It measures the upper bound on reuse, and
  its counters are what a scratchpad scheduler must reproduce. The memory the
  chain actually addresses is still an abstract delayed model — `mem_base_a`
  and `mem_base_b` point into nothing. Before this is a memory *system* rather
  than a *budget*, L2 needs a bank/buffer structure, a prefetch engine, and an
  arbitration policy between 20–28 arrays. **Section 4 says which comes first,
  and it is not the banks.**
- **No conflict model.** `sram_port` charges a fixed bytes/cycle; real banking
  has conflicts and refresh.
- **No prefetch-depth parameter.** `buffer_stages` now models *whether* load
  overlaps compute (see below), not how far ahead the scheduler runs.

## 6. A bug this question exposed

Asking about the cache hierarchy surfaced a real error in `cycles.py`'s
overlap model. It used to compute

```python
overlap = compute_cycles * (buffer_stages - 1)
dram_stall = max(0, dram_cycles - overlap)
```

which is dimensionally wrong — the amount of DRAM time you can hide depends on
how much you can *buffer*, not on how long the compute runs. At
`buffer_stages=3` it let a layer finish in **429k cycles while DRAM still
needed 461k** to deliver its operands: impossible at any buffer depth, because
no amount of buffering manufactures bandwidth.

The corrected model is two-sided:

```python
if buffer_stages <= 1:              # nothing overlaps
    total = compute + dram
else:                               # stream: DRAM runs with compute
    fill = dram / chunks * (buffer_stages - 1)
    total = max(compute + fill, dram)
```

so `total >= max(compute, dram)` always holds, and total is monotonic in buffer
depth. Four tests in `tests/test_cycles.py` now pin this — none existed before,
which is why the bug survived.

## 7. What this changes

Nothing about area or cost. What changes is where the risk sits:

1. **The scheduler is load-bearing, not the SRAM.** Capacity has orders of
   magnitude of margin on both levels. What has no margin is knowing what to
   fetch next — especially for 128-expert MoE, where the expert set changes
   per token.
2. **The triple buffer has a measured expiry date**: full coverage to ~300 ns
   loaded DRAM latency, failure past 400 ns. That is a number to re-check
   against the chosen DRAM part.
3. **L2 is the largest unbuilt block in the design.** It is 5.5% of the die,
   the second level of a hierarchy that currently exists only in arithmetic,
   and it has no RTL at all.
