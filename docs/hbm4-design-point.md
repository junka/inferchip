# The HBM4E design point — and what it flips

`make dp` — `model/hbm4_design_point.py`, `tests/test_hbm4_design_point.py`.

**Design point (2026-11-12): HBM4E, 4 × 64 GB = 256 GB at 8.2 TB/s**, replacing
LPDDR5X at 512 GB/s / 128 GB.

| | LPDDR5X (was) | HBM4E (now) | Delta |
|---|---|---|---|
| Bandwidth | 512 GB/s | **8.2 TB/s** | 16× |
| Capacity | 128 GB | **256 GB** | 2× |
| Latency | ~100 ns loaded | ~50 ns (on-package) | 2× better |
| Energy | 5.0 pJ/bit | 3.0 pJ/bit | 1.7× better |
| PHY on die | 512-bit LPDDR, 22 mm² | 4 × 2048-bit, **5.6 mm²** | smaller |
| Package | standard BGA | **2-reticle CoWoS** | much harder |
| DRAM cost | ~$512 | **~$23,040** | 45× |

> **HBM4E is an extrapolated part**, not an announced one. See
> `docs/hbm4-capacity.md` §6. This is a design target, and the allocation risk
> attached to it is the project's central commercial risk.

---

## 1. The bottleneck moved

This project's entire analysis has assumed decode is **bandwidth-bound** with
the array 99.9% idle. At 8.2 TB/s that reverses:

| | tok/s |
|---|---|
| DRAM ceiling (8.2 TB/s ÷ 2.106 GB/token) | **3,895** |
| **Array ceiling, batch 1** (S=128, 28 arrays) | **910** |

**HBM4E would be starved 4.3× at batch 1.** The memory decision is sound, but
it exposes an array-side limit that the narrow interface had been hiding.

> The array figure was 974 until the per-tile first-block fill was measured in
> RTL (`make sim-tiles`); see `docs/tile-seq.md` §4. It is 6.6% of decode
> compute, so 974 was optimistic by exactly that factor. The conclusion is
> unchanged — the ratio moves from 4.0× to 4.3×.

## 2. More arrays does not fix it

| Arrays | Batch | tok/s | DRAM needed |
|---|---|---|---|
| 28 | 1 | 910 | 1,916 GB/s |
| 56 | 1 | 1,338 | 2,818 GB/s |
| 112 | 1 | 1,609 | 3,389 GB/s |

Decode at batch 1 is a **GEMV**: one row of a 128×128 tile, 0.8% useful.
Splitting N across more arrays does not shorten the K-loop, so throughput
barely moves. **The array is not short on MACs — it is short on useful rows.**

## 3. What actually closes the gap

| Batch | tok/s | DRAM needed |
|---|---|---|
| 1 | 910 | 1,916 GB/s |
| 2 | 1,820 | 3,831 GB/s |
| **4** | **3,639** | **7,663 GB/s** ← DRAM binds here |
| 8 | 7,279 | 15,326 GB/s (exceeds the interface) |
| 32 | 29,116 | 61,303 GB/s |

**Batching is the lever.** At m=4 the array fills the tile and the interface is
exactly saturated. Beyond that DRAM binds again, which is the correct
behaviour.

But batching raises **aggregate** throughput and leaves **single-stream
latency** where it was. So it does not satisfy a per-user tok/s target.

The other option is a **GEMV datapath** — batching over the N dimension inside
one array instead of splitting it across arrays. That is an architecture
change, not a parameter.

## 4. Honest summary

| | |
|---|---|
| Die (compute only) | 372 mm² |
| TDP (compute) | 173 W |
| Silicon | $146 |
| DRAM | **$23,040** |
| Package | 2-reticle CoWoS (not in the figures above) |

**Single-stream decode at batch 1: 910 tok/s, array-bound.** The 200 tok/s
target is still met comfortably. But **8.2 TB/s buys nothing for one user until
the array side changes.**

What HBM4E *is* good for at this design point:

- **Batch throughput** — 3,895 tok/s at batch 4, and it saturates the interface
- **Context** — 256 GB holds weights plus very long KV
- **Prefill** — dense GEMMs use the array properly

What it is **not** good for yet: single-stream decode speed.

## 5. Two things the area/power numbers do not cover

`make dp` reports a die and a TDP. Neither is the design point's, and this
records why rather than leaving the caveat in prose.

### The reported die carried an LPDDR PHY — now fixed

`design_point_summary()` used to document that `area_power.py` models an LPDDR
PHY sized from bandwidth, note that at 8.2 TB/s this gives a nonsense die, and
then call `ChipConfig()` anyway — **whose default is 512 GB/s**, the LPDDR part.
The reported 372 mm² carried a 27.4 mm² LPDDR PHY.

`ChipConfig` now has a `memory` field. The two technologies are structurally
different rather than scaled versions of one another:

| | LPDDR5X | HBM4E |
|---|---|---|
| PHY width | derived from bandwidth (BW·8 / 8.533 GT/s pins) | **fixed 2048 bits per stack** |
| PHY area @ this design | 27.4 mm² (512 GB/s) | **5.6 mm²** (4 stacks) |
| At 8.2 TB/s | would demand 7,712 pins, 342 mm² | unchanged — width is not a function of rate |

So `make dp` now reports **353 mm²**, the design point's die, instead of an
LPDDR part wearing an HBM bandwidth.

The lesson is not the 19 mm². It is that **a caveat in prose does not remove a
term from the arithmetic.** The docstring said the right thing for months while
the code computed the wrong one, and nothing compared them.

### Both are charged at peak bandwidth, not at traffic

`power_estimate` multiplies `cfg.bw_gbs`, so memory power is charged as though
the part streams at its full interface continuously:

| | GB/s moved | GB/token | memory power @3.0 pJ/bit |
|---|---|---|---|
| interface peak | 8,200 | — | **429 W** |
| decode b1, 8-bit | 3,817 | 4.20 | 200 W |
| decode b1, 4-bit | 1,909 | 2.10 | 100 W |

So the design point's TDP is **~4× overstated if 4-bit decode is the typical
workload**, and correct only if the part is expected to sustain peak bandwidth.

Both figures are now produced by `memory_power_by_workload()` rather than typed
into this table, so the report and the docstring cannot drift apart again —
which is the mistake immediately above.

This is not specific to HBM — the same formula charges LPDDR at its peak too.
It is a question about what a TDP *means* (worst case for the cooler, or a
workload-weighted average), and it deserves its own decision rather than a
quiet multiplier change.

## 5b. The package fits one reticle — and that was hidden by a stale constant

`hbm_at_our_capacity()` computed the interposer with HBM3e constants baked in:
**24 GB per stack and 1.2 TB/s per stack**. At the 256 GB design point that
gave 11 stacks, **1.95 reticles** and a stitched interposer.

The design point is 4 stacks of 64 GB. Density is the *free* lever — bandwidth
comes from the 2048-bit interface, not from how many GB a stack holds
(`docs/hbm4-capacity.md` §1) — so:

| | stacks | interposer | reticles | package |
|---|---|---|---|---|
| HBM3e constants | 11 | 1,669 mm² | **1.95** | stitched mask |
| **HBM4E design point** | **4** | **805 mm²** | **0.94** | **one standard mask** |

That is not a 2× cost difference in the interposer; it is the difference
between a **normal CoWoS order and a custom stitching program**, with the
reticle-seam yield penalty that comes with the latter.

Two stale constants, one masked the other: the density was wrong (24 → 64 GB)
and the per-stack rate was wrong (1.2 → 2.05 TB/s). Using the 3e rate with a
4e stack count would have reported 4.8 TB/s for a part the rest of the project
models at 8.2.

## 6. What this means for the next piece of work

The memory decision is settled; the array shape is now the open question. Three
candidates, in ascending order of effort:

1. **Accept 910 tok/s** and position the product on batch throughput. Cheapest;
   leaves the single-stream story at 200 tok/s from LPDDR-era analysis.
2. **GEMV datapath** — restructure the array to batch over N within one tile,
   so one user's decode fills the array. This is the natural fix for the
   problem the memory decision exposed.
3. **Bigger tiles with m-blocking** — prefill-style blocking applied to decode,
   at the cost of latency.

Which one is right depends on what the product's single-stream claim needs to
be. That is the next decision, and it is now the *only* thing standing between
this design and B300-class decode throughput.

> **Why this was invisible before:** at 512 GB/s, DRAM capped decode at 243
> tok/s and the array could have done 910. The array looked like it had 4.3× of
> headroom because it had never been asked to go faster. Raising the interface
> 16× is what made the existing limit visible.
