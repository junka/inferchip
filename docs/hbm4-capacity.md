# Can HBM4 hold more than 128 GB?

`make hbm4` — `model/hbm4_capacity.py`, `tests/test_hbm4_capacity.py`.

**Yes — considerably more, and almost all of it comes from one lever.** The
question sounds like "how many stacks can we add", but at HBM4 the binding
constraint is not interposer area. It is **die perimeter**: every stack needs a
2048-bit PHY landing on the compute die's edge, and the edge runs out long
before the interposer does.

| Lever | What it costs |
|---|---|
| **More stacks** | More PHY sites on the die edge — expensive, and nearly exhausted |
| **Denser stacks** | Same PHYs, more GB each — free in package terms, on the vendor roadmap |

---

## 1. The cheap lever: stack density

HBM4's bandwidth is set by its 2048-bit interface, **not** by how many GB each
stack holds. So capacity scales at constant bandwidth, constant PHY count, and
constant package footprint — denser stacks are taller, not wider.

| Stack | GB/stack | 4 stacks | Bandwidth | Status |
|---|---|---|---|---|
| HBM4 8-high | 24 | 96 GB | 8.2 TB/s | **JEDEC, shipping** |
| HBM4 12-high | 36 | 144 GB | 8.2 TB/s | **JEDEC, shipping** |
| HBM4 16-high | 48 | 192 GB | 8.2 TB/s | **JEDEC, 2026–27** |
| HBM4E 16-high | 64 | 256 GB | 8.2 TB/s | *extrapolated* |
| HBM4E 20-high | 80 | 320 GB | 8.2 TB/s | *extrapolated* |

> **The last two rows are my extrapolation, not product datasheets.** They
> follow the 8→12→16-high and 24→32-Gbit trends. No announced HBM4E part was
> confirmed when this was written. Everything above them is JESD270-4 and safe
> to design against; everything at 256 GB and beyond depends on a product that
> may not exist in that shape.

**128 GB was never the ceiling — it was a choice.** 256 GB is 2× our target for
the same 4 stacks and the same 8.2 TB/s. It costs money, not bandwidth.

## 2. The expensive lever: more stacks

The compute die is ~338 mm² (18.4 mm side), perimeter **73.5 mm**. A 2048-bit
interface at a 40 µm bump pitch needs 82 mm of single-row edge.

| Estimate | Stacks allowed |
|---|---|
| Pessimistic (1 bump row) | 0.9 |
| Optimistic (4 bump rows) | 3.6 |
| Scaled from H100 (5 stacks / 115 mm) | **3.2** |

**Four stacks sits right at the edge budget** — which is consistent with every
shipping HBM part: they all use 4–8 stacks on one or two dies, and none pushes
past that. So "add stacks" is nearly exhausted at our die size. Doubling
capacity that way needs 4 more PHYs, i.e. roughly **double the perimeter**,
i.e. a bigger die or a second one.

> **This band is wide on purpose.** It is an area argument, not a floorplan.
> The pessimistic case says one stack, the optimistic says four — a 4× spread.
> It should not be quoted as a number until someone lays it out. What it does
> establish is that the perimeter, not the interposer, is what limits stacks.

## 3. What is reachable on one die

| Capacity | Configuration | Availability |
|---|---|---|
| 96 GB | 4 × 24 GB | now |
| 144 GB | 4 × 36 GB | now |
| 192 GB | 4 × 48 GB | 2026–27 |
| **256 GB** | 4 × 64 GB (HBM4E) | roadmap |
| **320 GB** | 4 × 80 GB | roadmap |

All at **8.2 TB/s**. Beyond ~320 GB the next step is a second die — reticle
stitching, die-to-die links, and a package carrying 8+ stacks. That is a
different product, not a bigger one.

## 4. The caveat that keeps reappearing

**More memory does not make decode faster.** At 8.2 TB/s the rate is ~3,900
tok/s on a 38B MoE, and that number is identical whether the package holds
128 GB or 320 GB.

Capacity buys **bigger models** and **longer context**, not speed. If the
question behind "more memory" is "can we run a larger model", the answer is
yes — up to 320 GB on one die. If it is "can we go faster", memory capacity is
the wrong lever and the answer is not in this document.

## 5. Implication for D10

If the HBM path is taken, the capacity target should probably not be 128 GB —
but the *ceiling* is 192 GB if you require a JEDEC-standardised part:

- **192 GB (4 × 16-high 48 GB)** is the highest capacity you can commit to
  today. That holds a 256B MoE at 4 bit with room for KV.
- **256 GB (4 × HBM4E 64 GB)** is 2× the target, same package, same bandwidth,
  and would hold a 400B MoE — but it depends on an unannounced part (§6).
- The cost of 256 GB is the DRAM delta: ~$85/GB × 256 GB ≈ $21,800, against
  ~$10,900 at 128 GB. Real money, but it buys a category of model.

The decision to make is which model class the product must serve. Once that is
named, the stack density follows, and it does not change the package, the PHY
count, or the bandwidth. **If that class needs more than 192 GB, the risk in
§6 becomes the project's central risk and allocation must be secured first.**


## 6. Risk: designing against HBM4E 20-high

The honest answer to "is 20-high in production": **no, and I should not have
presented it as if it were.** The 80 GB/stack figure is extrapolated. What
follows is what that costs if you design to it anyway.

| Severity | Risk | Consequence |
|---|---|---|
| **EXISTENTIAL** | **The part may never ship** | 20-high at 32 Gbit is a trend extrapolation. If vendors stop at 16-high/48 GB, the target is fictional. |
| **EXISTENTIAL** | **Allocation, not existence** | Even if it ships, HBM4-class supply is committed years ahead to NVIDIA/AMD/Google. A startup buys it by paying in advance. |
| **SEVERE** | **No drop-in fallback at the same capacity** | Best standardised part is 4 × 48 GB = **192 GB**. That is **−40%**. |
| **SEVERE** | **Package frozen before silicon** | 4 × 2048-bit PHY sites is a fixed floorplan. Changing stack count after tape-out is a package respin — the most expensive item in the BOM. |
| MODERATE | Stack yield | 20 dies per stack vs 12. KGD binning helps; product-of-yields does not forgive. |
| MODERATE | Thermal / warpage | Taller stack in the same 11 × 11 mm keep-out, more heat per mm². |
| LOW | JEDEC timing | The 2048-bit interface is already fixed; a density-only add is unlikely to break the PHY. |

**The 40% figure is the important one.** The downside is *not zero* — the
bandwidth is unchanged, because it comes from the 2048-bit interface, not from
stack density. Falling back to 16-high keeps all 8.2 TB/s and costs capacity.

## 6a. Cost and availability by stack height

| Stack | 4 stacks | $/GB | DRAM $ | Availability |
|---|---|---|---|---|
| HBM4 8-high | 96 GB | $70 | $6,720 | shipping today |
| HBM4 12-high | 144 GB | $75 | $10,800 | shipping today |
| **HBM4 16-high** | **192 GB** | **$80** | **$15,360** | **JEDEC, 2026–27** |
| HBM4E 16-high | 256 GB | $90 | $23,040 | unannounced |
| HBM4E 20-high | 320 GB | $95 | $30,400 | unannounced |

**Price barely moves with stack height** — $70 → $80 per GB from 12-high to
16-high is +7%. Taller stacks cost more per bit only through die count and
compound yield, and density offsets most of it. **16-high is not a cost
problem.**

> The $/GB figures are anchored on HBM3e at ~$70/GB with a modest height
> premium. They are estimates for planning, not quotes.

**16-high is a schedule problem.** It is JEDEC-standardised (JESD270-4 covers
8/12/16-high at 24 Gbit) but ramps **2026–27**, 12–24 months behind 12-high,
and allocation at the top of the stack height is the tightest. That is the real
constraint.

**20-high has no price because there is no part.** Do not budget against a
$/GB for silicon nobody has announced.

## 7. What you can actually design against

| Configuration | Capacity | Status |
|---|---|---|
| 4 × 24 GB | 96 GB | shipping |
| 4 × 36 GB | 144 GB | shipping |
| **4 × 48 GB** | **192 GB** | **JEDEC, 2026–27 — the safe ceiling** |
| 4 × 64 GB | 256 GB | extrapolated |
| 4 × 80 GB | 320 GB | extrapolated |

**192 GB is the highest capacity with a JEDEC-standardised part.** Beyond that
the design depends on a product that has not been announced.

## 8. If you want to design to 20-high anyway

That is a legitimate choice, but it should be made explicitly and hedged:

1. **Do not put 256/320 GB in the product spec.** Specify 192 GB as the
   supported configuration and treat higher capacity as a bonus if the part
   ships. A spec that promises unannounced silicon has no fallback.
2. **Design the PHY count for 4 stacks and no more.** That is what the die edge
   supports anyway (§2), so the package cannot get simpler later — but it also
   means a denser stack is a drop-in, which is exactly the hedge you want.
3. **Get an allocation commitment, in writing, before tape-out.** This is the
   existential risk, and it is a business task, not an engineering one. It has
   a multi-year lead time.
4. **Prototype against HBM4 12-high (36 GB).** Parts you can actually buy
   today. If the design works at 144 GB it will work at 192 and at 256 — the
   interface is identical.
