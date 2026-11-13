# Is anything faster than HBM?

`make ladder` — `model/memory_ladder.py`, `tests/test_memory_ladder.py`.

**Short answer: no, not in 2026, and not while also holding 128 GB.** HBM4 is
the next step and it is a real one, but it is a 1.7× on one axis, not a regime
change. There is no announced technology in 2026 that is both faster than HBM4
and able to hold a model this size.

---

## 1. "Faster" means three different things

Confusing them is how memory decisions go wrong.

| | |
|---|---|
| **Bandwidth** | HBM4 is 1.67× HBM3e per stack (2.0 vs 1.2 TB/s). A real step, not a regime change. |
| **Latency** | Nothing off-package beats HBM. On-die SRAM is ~100× faster to first word but cannot hold a model. |
| **Capacity** | Nothing beats HBM per unit of package area. This is the axis HBM actually wins, and the reason it exists. |

Our problem is **bandwidth** — decode is a streaming read of the active weights.
So the question reduces to: what is the fastest memory that holds 128 GB?

## 2. Every technology at 128 GB

| Technology | Devices | TB/s | Energy at 512 GB/s | Cost | Package |
|---|---|---|---|---|---|
| On-die SRAM (L2-class) | — | — | — | **37 reticles** | within the die |
| HBM4 16-high | 3 | 6.1 | 12 W | $11,520 | 2.5D interposer |
| **HBM4** | **4** | **8.2** | **12 W** | $10,880 | 2.5D interposer |
| HBM3e | 6 | 7.2 | 14 W | $8,960 | 2.5D interposer |
| GDDR7 | 43 | 5.5 | 25 W | $1,152 | board, many packages |
| LPDDR5X | 4 | 0.3 | 20 W | $512 | standard BGA |

Three things to read off this table:

1. **HBM4 at 128 GB is 4 stacks and 8.2 TB/s — B300 bandwidth parity.** And it
   needs *fewer* stacks than HBM3e, which means a smaller, simpler package.
2. **GDDR7 is the interesting middle option** — 5.5 TB/s (73% of HBM3e) for
   $1,152 of memory, an 8× cost reduction. But it needs **43 devices**, which
   is 43 packages on a board with ~1,400 traces, and that is a different kind of
   system problem.
3. **On-die SRAM is not in the contest.** 128 GB of it is ~32,000 mm² — about
   **37 reticles**. Its bandwidth is not even quoted, because scaling L2
   density across that area gives a meaningless number. On-die memory is the
   level *above* HBM in the hierarchy, not a replacement for it.

## 3. HBM3e → HBM4

| | |
|---|---|
| Bandwidth per stack | 1.71× |
| Capacity per stack | 1.50× |
| Energy per bit | 1.17× better |
| Cost per GB | 1.21× |
| Stacks for 128 GB | **4** (was 6) |
| Availability | 2026–27 |

HBM4 is worth having: same capacity in fewer stacks, better package, 8 TB/s.
It is not worth *waiting* for if the product needs to ship first — but the
interposer should be designed so HBM4 is a drop-in later. That is a floorplan
decision made once.

## 4. What would actually be faster than HBM

Three candidates, none shipping in 2026:

| | |
|---|---|
| **HBM4E / HBM5** | Continued scaling on the same package model. Roadmap, ~2028+. |
| **3D-stacked DRAM on logic** | DRAM directly on the logic die, TSV-bonded, no interposer. Removes the interposer entirely and shortens the wires further. The hard problem is heat — DRAM is temperature-sensitive and the logic is the heat source. Research and early samples, not a product. |
| **Optical / CXL far memory** | Moves data between packages, not within one. Solves **capacity**, not latency: CXL memory is 3–10× slower than local HBM. Complementary to HBM, not a replacement. |

None of them changes the answer for this design in the next product cycle.

## 5. So the answer

**Nothing shipping in 2026 is faster than HBM4 while also holding 128 GB.**
HBM4 is the ceiling for this design.

For the D10 fork this means the HBM option has a clear upgrade path:

| | HBM3e 6 stacks | HBM4 4 stacks |
|---|---|---|
| Bandwidth | 7.2 TB/s | **8.2 TB/s** |
| 38B MoE decode | 3,420 tok/s | ~3,900 tok/s |
| Package | 6 stacks flanking the die | 4 stacks, simpler |
| Status | shipping | 2026–27 |
| Allocation | sold out | **tighter** |

The last row is the practical problem, and it is the same one as before: HBM4
allocation will be scarcer than HBM3e's. If the product ships before 2027,
design against HBM3e and make HBM4 a drop-in.

## 6. What no memory technology fixes

The **5.1× compute gap**. Decode is memory-bound and stops caring, but prefill
and image generation are compute-bound and nothing here helps. If the product
needs to serve those workloads competitively, the answer is array area, not
memory.

And **software**. That caveat has not changed and is still the largest single
risk.
