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
| HBM4 8-high | 24 | 96 GB | 8.2 TB/s | shipping |
| HBM4 12-high | 36 | 144 GB | 8.2 TB/s | shipping |
| HBM4 16-high | 48 | 192 GB | 8.2 TB/s | shipping/2026–27 |
| HBM4E 16-high | 64 | **256 GB** | 8.2 TB/s | roadmap |
| HBM4E 20-high | 80 | **320 GB** | 8.2 TB/s | roadmap |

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

If the HBM path is taken, the capacity target should probably not be 128 GB:

- **256 GB (4 × HBM4E 64 GB)** is 2× the target, same package, same bandwidth.
  It would hold a 400B MoE at 4 bit (200 GB) with room for KV.
- The cost is the DRAM delta: ~$85/GB × 256 GB ≈ $21,800, against ~$10,900 at
  128 GB. Real money, but it buys a category of model rather than a percentage.

The decision to make is which model class the product must serve. Once that is
named, the stack density follows, and it does not change the package, the PHY
count, or the bandwidth.
