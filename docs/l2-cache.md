# `l2_cache`: measuring the reuse the model predicts

`make sim-cache` — `rtl/l2_cache.sv`, `sim/test_l2_cache.py`.

Every block below this has been simulated against an `mem_*` port that was an
abstract delayed model: addresses into nothing. That was honest while the
question was "does the sequencing work". It stops being honest now that the
question is **"how much L2 read bandwidth does a layer actually need"**.

`make cache` §4 predicts the answer from an LRU simulation of the sequencer's
request stream: the fused A+B request bounds reuse at the product of the two
operands' hit rates, 48.4% at prefill-4k proportions with enough capacity and
0% below the working set. This block measures the same thing in RTL, against
the stream the hardware actually emits.

## 1. It is a cache, and that is a deliberate contradiction

`docs/cache.md` argues that **neither on-die level should be a cache**: a
scratchpad makes the schedule statically analysable, and every transfer a
scheduled copy. A cache has tags, searches, and evicts, and its misses stall by
an amount the compiler cannot see.

So this block is not the design. It measures the **upper bound** — what perfect
reuse would give — and the `hits`/`misses` counters are what a scratchpad
scheduler has to reproduce. The datapath is ordinary on purpose; the counters
are the point.

It is also **blocking**: one request at a time, because a miss must not be
overtaken by a later hit. That costs throughput and the cost is counted in
`stall_cycles` rather than hidden.

The unit of storage is one **fused group** — the A bytes and B bytes a single
request returns — which is what makes the hit rule honest: a fused request hits
only if *both* operands are resident.

## 2. The RTL disagreed with the model, and the RTL was wrong

This is the reason the block exists, and it found what it was built to find.

At `CACHE_LINES=2` with 8 m-tiles walked twice, the reference LRU predicts
**0 hits**. The RTL reported **1**, then **3** at `CACHE_LINES=4`. Neither a
capacity nor a tagging error — the cause was the age counter:

```systemverilog
reg [3:0] age [0:LINES-1];   // saturates at 15
```

Once several lines share the maximum age, "evict the oldest" stops being a
unique choice and replacement silently degrades to arbitrary. The hit rate the
block exists to measure was being inflated by a 4-bit field.

The fix is to size age by `$clog2(LINES+1)` and saturate at the top of *that*
width. After it, RTL matches the exact LRU at every capacity:

| CACHE_LINES | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| exact LRU | 0 | 0 | 8 | 8 |
| RTL (before) | **1** | **3** | 8 | 8 |
| RTL (after) | 0 | 0 | 8 | 8 |

Two harness errors on the way, both worth recording because they look like RTL
faults:

- **The handshake direction was backwards.** `bk_ready` was declared an input
  and never driven, so it sat at 0 and every fetch stalled forever. The cache
  reports readiness; the memory presents data.
- **The response was dropped, not held.** The first version returned to `IDLE`
  whenever `resp_valid` was high, overwriting the register one cycle later
  while the consumer was still reading it — plausible operands from the *wrong*
  group. `resp_ready` now gates it, and `FAULT_DROP_RESPONSE=1`
  (`make sim-cache-fault`) proves the test catches the regression.

## 3. What the tests pin

| test | property |
|---|---|
| every response matches its request | a cache returning the wrong line corrupts silently |
| repeat of the same group hits | simplest reuse |
| one operand changing defeats the hit | **the product bound, in RTL** |
| response is held until taken | fault-injected, see above |
| a burst of requests is not dropped | every request accounted for |
| the reuse the model predicts | 0% below the working set, 50% above it |

The third is the one that matters beyond this block: holding A constant and
varying B is a *miss*, because a stored line is the pair. That is why the
fused request cannot beat `P(A)×P(B)` however much storage exists.

## 4. The request queue, and the requests it was losing

The cache serves one request at a time — a miss must not be overtaken by a
later hit — but `l2_loader` presents a request **every cycle it is behind** and
does not check `req_ready`. It treats the memory as a queue, which is what any
streaming producer does.

Measured before the queue existed, issuing four requests back to back:

```
k=0 req_ready=0  k=1 req_ready=0  k=2 req_ready=0  k=3 req_ready=1
FINAL hits=0 misses=1        (4 requests issued)
```

**One served, three silently dropped.** A dropped fetch returns the wrong `k`
to a reduction, so this is corruption rather than a slowdown — the same class
of failure as the phantom k-block in `docs/l2-chain.md` §6, and just as
invisible without a counter that accounts for every request.

A `QDEPTH`-entry circular queue now sits in front of the tag search. Only the
head is ever searched, which is what keeps responses in request order — and
order is required, not convenient: the loader writes each response to the
`k`-block position it asked for, so a reordered response lands in the wrong
place. After the queue, the same burst accounts for all four, and six for six.

Push and pop update their pointers from their own conditions rather than in an
`else`-chain. Chaining them is how a simultaneous push and pop loses one, and
the symptom is "the queue slowly fills" with no visible cause.

Both regressions are fault-injectable:

| fault | flag | test that must fail |
|---|---|---|
| response dropped after one cycle | `FAULT_DROP_RESPONSE=1` | `test_response_is_held_until_taken` |
| requests lost to a burst | `FAULT_DROP_REQ=1` | `test_a_burst_of_requests_is_not_dropped` |

## 5. What this does not establish

- **The scratchpad controller does not exist.** This measures a bound; reaching
  it by scheduling is the real work, and `docs/cache.md` §4 explains why the
  interface has to change before the banks do.
- **Capacity is a sample, not the design.** `LINES` spans the two regimes the
  model distinguishes; it is not sized to a layer.
- **The stream is the bench's, not `tile_seq`'s.** The requests here are the
  same *pattern* the sequencer emits, driven directly so the cache can be
  isolated. Wiring `l2_cache` between `tile_seq` and the memory, and comparing
  its counters against `make cache`, is the next step — and it is what turns
  this from a measurement into a substitute for the abstract model.
