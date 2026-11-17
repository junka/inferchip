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
| Package | standard BGA | **stitched CoWoS** | much harder |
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

## 1e. The K-split is array-solvable and memory-blocked

The array is the design point's limit at 910 tok/s, and the GEMV K-split is
implemented in RTL precisely to give it more useful rows at batch 1. It works —
and it cannot be built in int8.

| R | load ways | array ceiling | L2 read | vs A100 L2 density | buildable |
|---|---|---|---|---|---|
| 1 | 1 | 910 | 1,920 B/cyc | 76% | yes |
| 2 | 1 | **910** | 1,920 | 76% | yes |
| 2 | 2 | **1,656** | 3,840 | **152%** | **no** |
| 4 | 4 | 2,805 | 7,680 | 305% | no |

**R=2 doubles the array ceiling and needs 2× the L2 rate to do it.** The weight
bytes per token are fixed (one m-tile, each byte read once); the split only
makes them cross faster, so the rate scales with the speedup.

**R=2 on the existing port gains nothing** — 910 either way — because the fill
side becomes the limit. That is the RTL measurement: 130 cycles with `starve=31`
against 147 at R=1.

So the lever is **precision, not the split**. 4-bit weights halve the L2 rate,
which puts 4-bit + R=2 at 76% — the same headroom int8 + R=1 has today.

**Correction (`make fp4-l2`): that 76% is 4.00-bit arithmetic; with the MX
block exponent counted the figure is 80.8%.** The table above counts weight
bits only, but an MX block also needs a shared exponent, and it rides this same
L2 path:

| scheme | bits/elem | B/cyc | % of density |
|---|---|---|---|
| int8, R=1 | 8.00 | 1,920 | 76.0% |
| int8, R=2, W=2 | 8.00 | 3,840 | 152.0% — not buildable |
| fp4, R=2 (exponent free) | 4.00 | 1,920 | 76.0% |
| **fp4 + E8M0, R=2** | **4.25** | **2,040** | **80.8%** |
| fp4 + 4-bit exp, R=2 | 4.12 | 1,980 | 78.4% |

**The conclusion stands** — 80.8% is still under 100% and int8 + R=2 at 152%
still is not — but R=2 is 4.8 points worse than claimed, not exactly equal to
int8's headroom. A 4-bit exponent would recover most of it (`make fp4-exp`
measured that 4 bits suffice), but that is off the OCP MX spec.

**The one escape is closed (`make fp4-exp-ded`).** It would have been to derive
the exponent in the loader, so nothing extra crosses L2. That is impossible: an
MX scale is a power of two, so two blocks whose entries differ by an exact power
of two quantise to **bit-identical codes** —

```
block A: 1.0   / 0.25 = 4   (code 0100)
block B: 128.0 / 32   = 4   (code 0100)
```

— and no function of the codes can recover a 7-exponent gap that the codes do
not contain. Deriving it instead would require streaming **unquantised fp16**
weights through L2: 16 bits/element to save 0.25. The exponent must be stored,
so **80.8% is the number.**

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
| Package | stitched CoWoS, ~$1,102–1,779/unit at 10k (§5c) |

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

## 5b. The package is stitched — area said otherwise

`hbm_at_our_capacity()` computed the interposer with HBM3e constants baked in:
**24 GB per stack and 1.2 TB/s per stack**. Corrected to HBM4E's 64 GB and
2.05 TB/s, the design point is 4 stacks and 8.2 TB/s, and its interposer is
**805 mm² = 0.94 reticles**.

**That looks like a single standard mask, and it is not.** A reticle is
26 × 33 mm; the layout is a shape, not an area. Four 11 mm stacks plus a ~19 mm
die span **62 mm in one row**, or 41 × 22 mm with stacks flanking the die.
Neither fits.

| | area | layout | fits one? |
|---|---|---|---|
| design point, 4 stacks | 0.94 reticles | 62 × 11 mm | **no** |
| HBM3e, 6 stacks | 1.24 reticles | 41 × 22 mm | **no** |

So the package class is unchanged from the HBM3e configuration: **stitched**.

### This error has now been made twice

`docs/soc-hbm.md` §2 records it verbatim: *"An earlier version of this analysis
summed footprints and reported '1.2 [reticles]'"* — an area answer to a
geometry question. I repeated it, and this time it reached a commit claiming
"one standard mask".

The fix is `floorplan_fits_one_reticle()`, which checks the two arrangements
that are actually used against both reticle orientations, and **reports at
least 2 reticles whenever the shape does not fit** — because the area ratio
(63/26 × 11/33 = 0.8) would otherwise report "1".

**The real constraint is die perimeter, not interposer area.** Every HBM stack
needs its own 2048-bit PHY site on the die edge; that is what four stacks
cannot fit into one reticle's width. `docs/hbm4-capacity.md` §1 already says
this ("the binding constraint is not interposer area, it is die perimeter") —
and the model still computed area.

### What it costs

Passing only the area figure made a stitched interposer look single-mask:

| | interposer/unit | yields |
|---|---|---|
| area only (wrong) | $271 | 70%, one mask exposure |
| **shape-aware** | **$754** | 42%, stitched |

## 5c. The full BOM: HBM is 96% of it

The one number that decides whether this design point is a product:

| item | @1k units | @10k units |
|---|---|---|
| silicon (logic die) | $136 | $136 |
| **HBM4E 4 stacks** | **$23,040** | **$23,040** |
| CoWoS package (stitched) | $4,702–5,379 | $1,102–1,779 |
| **total** | **≈$27,900** | **$24,278–24,955** |

**HBM is 96% of the BOM.** Everything this project has spent its effort on —
the array shape, the GEMV split, the L2 port, the tile walk — moves the other
3.5%.

Packaging is the second term and it is **NRE-dominated below 10k units**: the
interposer itself is ~$270, while ~$4M of mask and qualification work amortises
over volume. At 1k units that NRE is $4,000/unit; at 10k it is $400.

> **Confidence: industry range, no supplier quote.** This project has no
> supplier, so these are ranges good enough to show *which term dominates*, not
> good enough to price a product. The interposer yield (55%), bond yield
> (99.5%^5 components) and assembly cost ($120) are representative figures, not
> measurements.

The conclusion is uncomfortable and worth stating plainly: **memory pricing is
the product's cost structure.** A 20% swing in HBM price moves the BOM more
than every architectural decision in this repository combined.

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
