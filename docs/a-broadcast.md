# A-broadcast: one fetch, N consumers

`make sim-abroadcast` — `rtl/a_broadcast.sv`, `sim/test_a_broadcast.py`.

Step 2 of `docs/next-step.md`. Decode at batch 1 splits the **N** dimension of
the weight matrix across arrays, so **every array needs the same activation
vector `A[k]`**. Fetching it once per array costs 28× the necessary traffic.

`model/l2.py` has assumed `broadcast_a=True` since it was written. Nothing in
RTL implemented it. This block does.

---

## 1. What it is, honestly

Logically it is a **net**: one input bus, N output buses, no gates. Synthesis
confirms that — 136 cells at N=4, 256 at N=28, depth 9, and almost all of it is
the ready AND-tree and the skew counter rather than the data path.

**The cost is wire, not logic.** At S=128 and N=28 the fanout carries
3.5 KB/cycle; how that routes is a place-and-route question this project cannot
answer yet. Reporting "zero gates" as "zero cost" would be wrong.

## 2. What the contract is

The block exists to make three things explicit and testable:

| | |
|---|---|
| **identical data** | every consumer sees byte-identical operands on the same cycle |
| **lockstep** | `in_ready` is the AND of live consumers — no array advances while another stalls |
| **masking** | a deselected consumer is excluded from the AND, so the fanout does not need a power-of-two count |

Lockstep is the one piece of real logic, and it is not optional. Each array
consumes `A[k]` and its own `B[:,k]` on the same cycle. If one array ran ahead,
its `k` would no longer match the broadcast `A` and products would be computed
from **mismatched operands** — a corruption that produces plausible numbers
rather than an error.

That is why the block also counts `skew_events`: a consumer that is valid but
not ready while another is ready. The counter must stay zero, and the testbench
asserts both that it fires on disagreement and that it does not fire when
everything agrees.

## 3. A correction this step forced

While working out what multicast saves, I found the earlier traffic model had
A duplicated **at DRAM**. It is not:

- One layer's `A` slice is at most 864 KB
- L2 is 64 MB

So `A` crosses DRAM **once per layer** and is duplicated **L2 → array**. The
28× is a *local* bandwidth problem, not a DRAM one:

| Level | bytes/token | note |
|---|---|---|
| DRAM | 4.29 GB (B 4.20 + A 0.099) | → 1,909 tok/s at 8.2 TB/s |
| **L2 → array** | **9.13 GB (B 4.20 + A 4.93)** | the real 28× problem |

This matters because it moves the lever: multicast saves **L2 read bandwidth**,
which `model/l2.py` already charges at 1.44 TB/s at batch 1 — right at the SRAM
audit's supply ceiling of 1,920 B/cycle. Without broadcast the demand would be
2,693 B/cycle, **2.8× over the ceiling**. So the block is not an optimisation;
it is what makes the L2 budget close at all.

## 4. What is still missing

The broadcast exists as a block; it is **not wired into `array_layer`** yet.
That needs a top level with several arrays and a loader that drives one stream —
i.e. the first multi-array assembly, which this project does not have.

So the honest status is: the contract is built and verified, the saving is
quantified, and the integration is the next piece of work.

## 5. Where this leaves the ranked plan

| Step | Status |
|---|---|
| 1. Widen the load port | **done** — fill halves at zero area cost (`docs/tma.md` §7) |
| 2. A-multicast | **block built and verified**; integration pending |
| 3. 4-bit MAC datapath | not started — needs a new multiplier and numeric contract |

With steps 1 and 2 in place the memory ceiling moves from 1,063 to 1,630 tok/s,
which puts the **array** — at 1,882 — back on top as the binding constraint for
the first time.

## 6. Where the broadcast actually lives: `multi_array` (2026-11-12)

`a_broadcast.sv` is the general N-way fanout with an explicit ready AND-tree.
The first real multi-array assembly does **not** instantiate it, and that is a
deliberate simplification worth being explicit about.

### The two shapes of the same idea

| | `a_broadcast.sv` | `multi_array` |
|---|---|---|
| use case | arrays may slip | arrays advance together |
| lockstep | enforced by a ready AND-tree | a property of identical control |
| fanout | wires + arbitration logic | wires only |

`multi_array` starts every array from one `start`, with identical parameters
and identical control, so they cannot diverge — the fanout is a wire and the
AND-tree has nothing to arbitrate. `a_broadcast.sv` remains the right block for
a design where arrays can slip (different K, different k_blocks, or an
interconnect that stalls one of them).

Being clear about which case applies is cheaper than building the general one
and hoping the simple case still works.

### What the assembly guarantees

```
A[k]   one vector, fanned out to every array   -> 1 fetch
B_j[k] array j's own weight columns            -> 1 fetch per array
```

Three tests per configuration:

1. each array uses its **own** weights against the shared activations
2. every array finishes on the **same cycle** (`all_done` is the AND of `done`)
3. all-ones reaches `K` in **every** array, which is only possible if the
   shared `A` actually arrived

A `lockstep_error` flag latches if any array reports done while another has
not. That is a design error rather than a runtime condition, so it latches
instead of being retried.

Verified at N=2/4, S=4/8, R_SPLIT=1/2.

### Two testbench bugs worth recording

Both produced **green tests that checked nothing**, which is worse than a
failure:

- the drain check **returned early** when a row looked empty, so it passed
  without asserting. Now every array must produce a row.
- the sampler did not gate on `drain_valid`, so in GEMV mode it read an
  intermediate cycle and got `K/R` instead of `K`. That looked exactly like a
  reduction bug and cost a detour — the fix was in the harness, and
  `multi_array` now exports `drain_valid` precisely so a caller cannot make
  that mistake.

The general lesson from this project's recurring pattern: **a right-shaped but
wrong-valued result points at the harness first.**
