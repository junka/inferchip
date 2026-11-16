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

## 2. Tile order is a memory decision

Row-major: `mt` outer, `nt` inner. Consecutive tiles then reuse the **same A
rows**, so A can stay resident in L2 across a whole row of tiles. At decode A is
the operand that gets re-read for every `n_tile`, so this is the cheaper order.
The order does not affect correctness, which is why it is asserted directly
rather than inferred from values.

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

## 5. Bugs this step found, in the order they appeared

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

## 6. Where this leaves the design

The RTL can now run a full layer for a single precision, single configuration,
with a modelled memory. Remaining gaps in the order they will bite:

| gap | why it matters |
|---|---|
| L2 itself | `mem_*` is still an abstract delayed model |
| A reuse across `n_tile` | the sequencer *orders* tiles for it but nothing caches A |
| multi-layer chaining | layer `L+1` reads layer `L`'s output; C placement is undecided |
| the 9–10% overhead | now measured, not modelled |
| precision | one 8-bit datapath; fp16/fp8/fp4 are a numeric-contract project |

The first two are the same work: A staying resident across a row of tiles is
what makes the row-major order worth having, and that is an L2 question.
