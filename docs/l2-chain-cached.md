# `l2_chain_cached`: the chain against a real memory level

`make sim-cached` — `rtl/l2_chain_cached.sv`, `sim/test_l2_chain_cached.py`.

`l2_chain` has always been verified against an abstract delayed model: addresses
into nothing, latency as a testbench parameter. That was honest while the
question was *does the sequencing work*. It stops being honest once the question
is *how much L2 read bandwidth does a layer need*, because the answer depends on
a hit rate, and nothing in the chain had one.

This wrapper puts `l2_cache` between the loader and external memory. It is the
first time a reduction in the chain reads operands that came through a level
which either **had them or did not**.

## 1. Why a wrapper and not a parameter

A `USE_CACHE` flag inside `l2_chain` would make one module mean two things, and
the timing differs: with a cache the loader stalls on a miss, without one it
stalls only on latency. Separate tops keep the existing bench testing exactly
what it tested before, and make the comparison a comparison of runs rather than
of branches.

## 2. The one piece of glue that matters

The loader drives `mem_req` as a **one-cycle pulse** and does not check whether
the receiver took it. The cache's `req` is level-sensitive and consumed only
when `req_ready` is high. Connecting them directly loses every request presented
while the cache is busy — measured on a bare cache as **4 issued, 1 served,
3 dropped** (`docs/l2-cache.md` §4).

So the pulse is **held** until the cache takes it, and the `k` is latched with
it. Holding the flag while letting `k` float is how a request gets paired with
the next one's index.

## 3. The depth contract, which nothing used to check

```
loader:  can_issue only while outstanding < MAX_OUT   -> at most MAX_OUT
cache:   a request enters on present, leaves when its response is TAKEN
```

Those are the same set, so **`QDEPTH >= MAX_OUT` is sufficient** and the loader
cannot overrun the queue. Below that, every burst loses `MAX_OUT - QDEPTH`
requests silently. The defaults happen to match (4 and 4); this module checks the
relationship at elaboration instead of relying on the coincidence.

## 4. The measurement, and why it is the point

Run the same reduction twice. The second pass asks for exactly the groups the
first installed:

| `CACHE_LINES` | cold pass | warm pass | effect |
|---|---|---|---|
| 8 (working set does not fit) | 157 cycles, 0 hits | 157 cycles, 0 hits | none |
| 64 (fits) | 157 cycles, 0 hits | **93 cycles, 32 hits** | **41% faster** |

This is the reuse `make cache` §4 predicts, measured on the stream the hardware
actually emits rather than on a bench-authored pattern. And the second column
that matters is *cycles*: a hit rate that did not translate into time would mean
the cache sits off the critical path — a failure mode a hit count alone cannot
detect.

The `LINES=8` row is the model's "below the working set → 0%" claim in RTL. It is
not an assertion about a number; it is the relationship, and it holds in both
directions.

## 5. The correction: one layer has ZERO fused reuse

The 41% above is a **repeat of the same reduction**. Running a whole layer
through the same cache (`tile_seq CACHED=1`, `LAYER_M=16 LAYER_N=16`) gives:

| CACHE_LINES | layer cycles | hits | misses |
|---|---|---|---|
| 8 | 1313 | **0** | 256 |
| 64 | 1313 | **0** | 256 |

Zero hits at any capacity, and that is not a defect — it is arithmetic. A tile
walk visits each `(mt, nt)` exactly once per layer, and a fused request is
`(base_a, base_b, k)`. A is reused across `nt` and B across `mt`, but **they are
never the same pair**:

```
n inner: 128 fused groups, 128 unique -> revisit rate 0.0%
m inner: 128 fused groups, 128 unique -> revisit rate 0.0%
```

So `make cache` §4's 48.4% is a figure for reuse **across passes or layers**,
not within one. This measurement does not refute the model — it sharpens it.
The fused request shape does not merely cap reuse at `P(A)×P(B)`; within a
single layer it yields **exactly zero**, because no fused group ever repeats.

That also explains why the walk-order work (`docs/tile-seq.md`) buys nothing
today: the ordering makes A's and B's repeats contiguous, but with a fused
cache line those repeats are not cache hits at all.

## 6. The cost of putting the cache in the path: 141%

The layer takes **1313 cycles with the cache and 545 without**. Decomposed:

| term | cycles |
|---|---|
| ideal (8 tiles x `N_KB*K_BLOCK + 2S-1`) | 312 |
| without the cache, measured | 545 |
| **with the cache, measured** | **1313** |
| memory stall inside the cache (`l2_stall_cycles`) | **0** |
| feeder starvation | 376 |

`l2_stall_cycles` is **zero**: the backing store always answers immediately.
The cost is not memory latency, and it is not a miss rate — it is
**serialisation**. The cache occupies itself for 3 cycles per miss
(`IDLE -> FETCH -> RESP -> IDLE`) and 2 per hit, against an abstract model that
accepts a group every cycle:

```
256 requests x 3 cycles occupancy = 768 cycles
545 + 768 = 1313  -- exact
```

So this block, as built, is a **measurement harness and cannot be the memory
level of the real design**. At the design point (S=128, K_BLOCK=256, N_KB=20) a
tile needs 0.95 groups per array cycle, and a blocking cache serving 1 group per
3 cycles would be **3x too slow** — decisively binding, not marginal.

A streaming cache must accept a request while a previous miss is in flight. That
is a different structure — a completion queue plus per-line state — not a deeper
request queue. The in-flight bound is already known: `MAX_OUT` (4), from the
depth contract in §3.

### Fixed: the cache is pipelined, and the 768 cycles are gone

The blocking state machine was replaced with a three-stage pipeline — SEARCH
pops the request queue and allocates a pending slot, FILL accepts backing data
into the line and its slot, EMIT drives the head slot out. Responses still leave
in request order, because they leave from the head of a pending ring rather than
as they complete.

| | layer cycles | vs uncached |
|---|---|---|
| no cache | 545 | — |
| blocking cache | 1313 | +141% |
| **pipelined cache** | **737** | **+35%** |

That removes 576 of the 768 serialisation cycles. The remaining 192 are **not
the cache's**: the request queue averages **0.35 entries deep, maximum 1**,
against a depth of 4. The cache is never back-pressured, so it is not the limit
— the loader cannot feed it faster, and the uncached run is slowed by the same
thing (545 cycles against an ideal 312).

Also load-bearing: `fill_pend` marks lines currently being filled and excludes
them from victim selection. Without it two misses in flight can choose the same
line and overwrite each other, and the resulting failure looks like a tag bug.

### What this reorders

The earlier plan was "split the A and B request streams, worth up to 2.67x less
backing traffic". That is still true and still unbuilt — but it is **not the
next step**, because backing traffic is not what binds here. With
`l2_stall_cycles` at zero and the request queue never filling, splitting the
streams would buy nothing measurable. **The loader is the constraint.**

## 7. What this does not establish

- **One reduction, not a layer.** `l2_chain` does a single reduction per
  `start`; the multi-tile reuse the walk order exists for is a `tile_seq`
  property, and wiring the cache under `tile_seq` is the next step.
- **The capacity is a sample.** `LINES` spans the two regimes; it is not sized
  to a layer.
- **The cache is still the measurement block**, with tags and eviction, which
  the design argues neither level should have. What this establishes is that
  the reuse is real and convertible into cycles. Turning it into a scratchpad
  schedule — where the controller decides what is resident — remains the work.
- **The residual 35% is the LOADER, not the memory level** (§6). The request
  queue never exceeds one entry against a depth of four, so the cache is idle
  waiting for requests. Splitting the A/B streams or deepening the cache would
  not move this; the loader is the next thing to look at.

## 8. Harness traps worth recording

`all_done` is `&done`, and `done` is a **single-cycle pulse**. Reading it after
a `Timer(1ns)` delay samples the following cycle and misses it, which presents
as "the chain never finished" while `idle` is already high. The bench now
samples in the pre-update view, which is the same discipline the memory models
needed (`docs/l2-chain.md` §5).

The other trap: a list comprehension using `k` as its loop variable shadows a
module-level name and produces `UnboundLocalError`, which reads like a missing
variable rather than a shadowing bug.
