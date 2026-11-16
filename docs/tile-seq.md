# A whole layer: `tile_seq`

`make sim-tiles` — `rtl/tile_seq.sv`, `sim/test_tile_seq.py`.

Everything below this block computes **one** `(m_tile, n_tile)` output tile over
the whole K. A layer is many such tiles. Until now nothing sequenced them:
`l2_chain` runs a single reduction per `start`, so the RTL could do exactly one
tile while `model/cycles.py` assumed thousands.

This is the first bench that runs **more than one reduction**, and that is what
makes it worth a block of its own — two classes of defect exist only here.

## 1. The address geometry is the whole point

A is `[M][K]`, B is `[K][N]`, C is `[M][N]`. Output tile `(mt, nt)` needs

```
A rows mt*S .. mt*S+S-1, all K   -> flat offset mt*S*K
B all K, cols nt*S*N ..          -> flat offset nt*S*N
```

and the reduction runs over `k = 0..K`, so each base is fixed for the whole
tile. The two bases are **unrelated to each other**.

That is why `l2_loader` gained a second base port. It previously had one
`BASE_K` parameter and one abstract `mem_addr` that stood for A and B at once —
exactly enough for one tile, and impossible to express a layer with, because
there is no address on which tile 0's A and tile 1's B agree.

Both are now latched on `start`, so a sequencer can change them between
reductions without racing the loader.

## 2. Tile order, and why the original choice was wrong

The order is a bandwidth decision, not a correctness one: either walk produces
identical results, and an earlier version asserted row-major (`nt` inner)
because "consecutive tiles reuse the same A rows".

**That reasoning held only at decode, where it does not matter.** Measured
against the design point (S=128, K=5120, N=4096, 28 arrays):

| shape | M_TILES | N_TILES | A slice/tile | B slice/tile | n inner | m inner |
|---|---|---|---|---|---|---|
| decode b1 | 1 | 2 | 10 KiB | 10 MiB | 10.0 MiB | 10.0 MiB |
| decode b4 | 1 | 2 | 41 KiB | 10 MiB | 10.0 MiB | 10.1 MiB |
| prefill 1k | 8 | 2 | 1.25 MiB | 10 MiB | 81.2 MiB | 12.5 MiB |
| prefill 4k | 32 | 2 | 1.25 MiB | 10 MiB | 321.2 MiB | 12.5 MiB |

At decode A is 10 KiB, so its 2× redundancy is 0.1% of traffic and the choice
is free. At prefill 4k A is 40 MiB and B 20 MiB, and `nt`-inner re-reads B once
per m-tile — 32 times.

The rule is: **the inner loop should be the dimension whose per-tile slice is
smaller**, because the inner slice is what gets re-read for every outer step.

```
n inner:  cost = a_slice + b_slice * M_TILES
m inner:  cost = b_slice + a_slice * N_TILES
```

`tile_seq` now resolves this at elaboration from the slice sizes (`ORDER=0`,
auto), with `ORDER=1`/`ORDER=2` to force a walk. Auto is the default so a shape
change cannot silently pick the expensive order, and the test asserts that auto
matches the cheaper cost.

### The correction worth recording

An earlier draft of this section claimed the wrong order costs **26× in L2
bandwidth at prefill 4k (1,799 vs 70 B/cycle against a supply ceiling)**. That was
a **with-cache** figure. The chain has no cache, so both orders issue the *same
total requests* — measured in RTL at M=16/N=16: A is 256 requests for 128 unique
groups and B 256 for 64, whichever order is selected.

What the order changes is whether the repeats are **contiguous**, which is the
precondition for any cache to hit. Measured on the same shape:

| walk | B base changes | cold misses an ideal cache would take |
|---|---|---|
| `nt` inner | 7 | 8 |
| `mt` inner | **1** | **2** |

So the honest claim is: the order buys nothing today and makes the reuse
**possible**; the 26× is what it becomes worth once something caches. Recording
the difference matters, because "we reordered the loops and got 26×" is a result
this design cannot yet deliver.

## 3. What the tests prove

The data is constructed so **every tile's answer differs from its neighbours'.**
A sequencer stuck on tile 0 would produce perfectly formed, perfectly wrong
output — every tile identical — so a test checking "a plausible value" would
pass while the sequencer did nothing.

1. **Every tile gets its own data.** All tiles checked, and the test also
   asserts no two tiles produced the same row — catching a frozen sequencer
   even if the expected values happened to be close.
2. **Order is row-major**, asserted directly.
3. **Inter-tile overhead is measured**, reported, and only weakly bounded. A
   tight bound would fit the test to the current implementation.

Fault injection confirms test 1 discriminates: freezing `b_base` so every
`n_tile` reads column 0 makes it fail immediately (`make sim-tiles-fault`).

## 4. Measured against the model: a missing 48%

`model/cycles.py` at the time of this measurement charged `K + 2S - 1` per tile
plus `S` for the output drain. Same configuration, model against RTL:

| M | N | tiles | model | RTL | model/tile | RTL/tile | gap/tile |
|---|---|---|---|---|---|---|---|
| 8 | 16 | 4 | 172 | 254 | 43.0 | 63.5 | **20.5** |
| 16 | 32 | 16 | 688 | 1022 | 43.0 | 63.9 | **20.9** |

The gap is **48%**, and it is the same per tile at two different layer sizes —
so it is a fixed per-tile cost, not a scaling error.

**The cause is the first-block fill.** The array cannot begin until k-block 0
is complete (`l2_chain` waits for `kb_ready[0]`), and that fill is a full
`K_BLOCK / LD_WAYS` load — 16 cycles here, 37% of a 43-cycle tile. The model
assumes the pipeline starts with data already present.

| component | per tile |
|---|---|
| model: `K + 2S-1` compute | 39 |
| model: `S` drain | 4 |
| **first-block fill** | **16** |
| handshake + drain sequencing | ~4.5 |
| **RTL actual** | **63.5** |

This matters more than it looks. At these shapes the fill is 37% of a tile; at
the real design point (S=128, K_BLOCK=256, N_KB=20) a tile is ~5,400 cycles and
a 256-cycle fill is 5% — so the model is closer to right there. But **tile
count in the model is `m_tiles × n_tiles`**, and for short-K layers (attention!)
tiles are numerous and short, which is exactly where this term dominates.

**The model now charges it** (`TileConfig.load_ways`), so the table above is the
*before* picture. Re-running the same comparison:

| M | N | tiles | model | RTL | residual | per tile |
|---|---|---|---|---|---|---|
| 8 | 16 | 4 | 236 | 254 | 18 | 4.5 |
| 16 | 32 | 16 | 944 | 1022 | 78 | 4.9 |

The residual is the drain sequencing and launch handshake — the `~4.5` in the
component table. It is **deliberately not added to the model**: it was measured
at one value of S, and a constant fitted to a single point is worse than a
documented gap. What would settle it is the same comparison at S=8 and S=16,
where the term either stays ~4.5 (a sequencer constant) or scales with S (a
systolic artefact). Until then the model is **~4.5 cycles per tile optimistic**,
which at these shapes is 7%.

### A smaller overhead, also uncharged

Every cycle the sequencer is active with no reduction streaming — the drain
sequencing and launch handshake, excluding the fill above:

| config | layer cycles | tiles | overhead | per tile |
|---|---|---|---|---|
| M=8, N=16 | 254 | 4 | 22 (8.7%) | 5.5 |
| M=16, N=32 | 1022 | 16 | 106 (10.4%) | 6.6 |

The first version of this counter read **zero**, and the reason is worth
recording: its enable required `!pending_q`, but `pending_q` is raised on the
cycle a tile finishes, so the counter was never enabled. A measurement that
reads zero because its enable is never true looks like good news and is worse
than no measurement at all.

## 5. Where the layer's time actually goes

After the cache work (`docs/l2-chain-cached.md` §6) made the memory level
transparent, the remaining question was what still costs time. The answer is
**not the loader's rate**: instrumented over a whole layer (M=16, N=16, 8
tiles),

```
layer 545 cycles
  loader active              280  (51%)
  loader finished, array busy 265  (49%)
  sequencer not busy            0
```

`can_issue` is high in **91.4%** of the loader's active cycles, `may_write` in
100%, `outstanding < MAX_OUT` in 100%. The loader is not slow — it is **idle
half the time**, and its active cycles already deliver ~1 group per cycle.

The 265 idle cycles decompose per tile into ~26 + ~7:

| term | per tile |
|---|---|
| loader finished, array still consuming its last k-block | ~26 |
| drain handshake (`acc_drain` + state transitions) | ~7 |

**Two different idle measures, and they are not the same thing.** The 43%
above is array idle. A separate instrument — the loader's own `active` flag —
gives, at M=8/N=16 (4 tiles):

| | total | loader active | array consuming a filled buffer | genuinely idle |
|---|---|---|---|---|
| R=1 | 269 | 140 (52%) | 110 | 19 |
| R=2 | 170 | 76 (45%) | 75 | 19 |

The middle column is **not a stall**: the array is draining buffers the loader
has already filled. The last column is the real idle, and it is **19 cycles at
both R** — the K-split does not change it.

That distinction matters when reading the earlier 43%: array-idle counts the
drain as lost time, which it is for the *array*, but it is not time the loader
could have used unless it were allowed to run into the next tile.

Nothing overlaps **across** tiles. The loader's buffers are triple-buffered
*within* one reduction (`docs/rtl-feed.md`), but a tile cannot begin loading
until the previous tile's reduction has fully finished and drained.

### But the size of that opportunity is a small-configuration artefact

The headline 43% array idleness above is measured at **S=4, K_BLOCK=16**. The
first-block fill is a fixed `K_BLOCK/ways` per tile while a tile is
`N_KB*K_BLOCK + 2S - 1` cycles, so the ratio collapses as the design grows:

| S | K_BLOCK | N_KB | ways | tile | fill | fill / tile |
|---|---|---|---|---|---|---|
| 4 | 16 | 2 | 1 | 39 | 16 | **41.0%** |
| 8 | 32 | 4 | 1 | 143 | 32 | 22.4% |
| 8 | 64 | 8 | 2 | 527 | 32 | 6.1% |
| 128 | 256 | 20 | 1 | 5375 | 256 | 4.8% |
| **128** | **256** | **20** | **2** | **5375** | **128** | **2.4%** |

At the design point the overlap is worth **2.4%**, and at decode (1×2 tiles)
there is barely a tile boundary to overlap across at all.

Two further points that make this the wrong next step:

- **The model already charges it.** `model/cycles.py` has had `first_fill`
  since the earlier measurement, and it is what moved the decode ceiling from
  974 to 910 tok/s. So this is a 2–5% *improvement on the model*, not a
  correction to it — a different kind of win from the ones this project has
  been finding.
- **Decode is array-bound.** `make dp` puts the array at 910 tok/s with the
  array itself the limit, so at 1×2 tiles per-tile overhead cannot be binding.

So the 43% is real and the trace above is worth having, but it is **not a
reason to restructure the tile boundary**. Recorded rather than built, and the
next step should be chosen against the design point rather than against the
harness configuration.

## 6. Bugs this step found, in the order they appeared

Each is a real defect, not a harness slip.

**A stale `run_kb` deadlocks every reduction after the first.** `run_kb` is the
feeder's live counter and is not reset by `start` — it holds the previous
reduction's final value until the array begins streaming. Computing the loader's
lookahead window as `wr_kb - run_kb` then gives `0 - N_KB`, which underflows in
9-bit unsigned to ~500: the loader concludes it is far behind, `in_window` goes
false forever, and the reduction hangs with `active` high and no request issued.

Fixed by measuring the initial fill from the reduction's start (`wr_kb < N_BUF`)
rather than from a stale reader position. Invisible with one reduction per
reset, which is why the single-tile chain bench never saw it.

**Tile counters advanced on the same edge as the launch.** The next tile started
in the cycle `chain_done` arrived, and `mt_q`/`nt_q` update on that edge — so
tile 2 launched with tile 1's addresses. Fixed with an explicit `pending_q`
that is cleared one full cycle after the counters move.

**Drain had to move inside the sequencer.** It was caller-owned, which left a
race: the caller pulsed drain, the sequencer launched the next tile in the same
cycle, and the drain read accumulators already being cleared. It also produced
the tell — `inter_tile_cycles` read zero because there was genuinely no gap.
A reduction is only finished once its accumulators are out, and the sequencer is
what knows that.

**Three wrong attempts at a one-cycle drain pulse.** `acc_drain` restarts its
row counter every cycle `drain` is high, so a *level* hangs the drain forever
with data streaming out. A `q && !q` feedback oscillates. A flag set on entry
and cleared on completion never clears, because the completion condition is what
the flag prevents. What works is the **rising edge of the state**:
`drain = draining_q & ~draining_q_delayed`.

**The bench treated `base_a` as a row index.** The hardware sends a flat element
offset (`mt*S*K`), so tile 2 — the first tile on the second m-row — indexed A at
row 128 of an 8-row matrix and read zeros. The tile came out silently *empty*
rather than wrong, which is why it looked like a sequencer problem.

## 7. Where this leaves the design

The RTL can now run a full layer for a single precision, single configuration,
with a modelled memory. Remaining gaps in the order they will bite:

| gap | why it matters |
|---|---|
| L2 itself | `mem_*` is still an abstract delayed model |
| Operand reuse | the sequencer orders tiles so reuse is contiguous, but nothing caches A or B — and with a *fused* line a single layer has **zero** reuse (`docs/l2-chain-cached.md` §5) |
| multi-layer chaining | layer `L+1` reads layer `L`'s output; C placement is undecided |
| the 9–10% overhead | now measured, not modelled |
| precision | one 8-bit datapath; fp16/fp8/fp4 are a numeric-contract project |

The first two are the same work: A staying resident across a row of tiles is
what makes the row-major order worth having, and that is an L2 question.
