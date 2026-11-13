# HBM on a SoC

`make soc` — `model/soc_hbm.py`, `tests/test_soc_hbm.py`.

**Question (2026-11-12):** if we commit to HBM and build a SoC instead of an
add-in card, the customer never has to integrate HBM into a motherboard — does
that make the HBM path workable?

**Half of that premise is right, and the half that is wrong is the one that
decides the project.**

| | |
|---|---|
| **Right** | An SoC with HBM in-package is a normal product shape. The customer mounts one package, exactly as with a phone or appliance SoC. Nobody integrates HBM into a motherboard. |
| **Wrong** | "The customer must not deal with HBM" was never the obstacle. The obstacle is that **we** must secure CoWoS interposer capacity and HBM3e allocation — both sold out years ahead and committed to NVIDIA/AMD. |

**Choosing SoC moves the hard part from the customer onto us. It does not
remove it.**

---

## 1. The package is H100-class

| | |
|---|---|
| Reticle | 26 × 33 mm = 858 mm² |
| Compute die | 338 mm² = 18.4 × 18.4 mm |
| HBM3e stack keep-out | 11 × 11 mm |

| Stacks | Layout | Area | Reticles | Note |
|---|---|---|---|---|
| 6 | 1 row (3/side) | 1,551 mm² | 1.8× | **84 mm wide** |
| 6 | 2 rows (2/side) | 1,372 mm² | 1.6× | **62 mm wide** |

**Area is not the constraint — width is.** One row is 84 mm across against a
26 mm reticle: an area ratio of 1.8 that no standard stitch produces. Even two
rows is 62 mm wide, so this is a **2-reticle-column stitched interposer** at
best — exactly the H100/B200 class of package.

> An earlier version of this analysis summed footprints and reported "1.2
> reticles". That was wrong twice: it ignored that stacks must *flank* the die
> (so width grows), and it treated an area ratio as a manufacturability check.
> A team reading only the area would badly under-estimate the flow.

## 2. Cost: HBM is essentially the entire BOM

| | |
|---|---|
| Compute silicon (372 mm², N5) | $146 |
| **HBM3e 6 × 24 GB** | **~$9,600** |
| Interposer + assembly | $140–270 |
| **Total** | **~$9,900–10,000** |

HBM is **>95%** of the package cost. The interposer and assembly are noise next
to it. This is also why the B300 comparison came out roughly level on $/tok/s:
**both parts are mostly DRAM.**

## 3. Package yield

| Stack yield | Package yield |
|---|---|
| 99.5% | 70.6% |
| 98.0% | 64.5% |
| 95.0% | 53.5% |
| 90.0% | **38.7%** |

Known-good stacks are binned before assembly, so this is a product of yields,
not a rework cost. At 99.5% per stack the penalty is small; at 90% it removes
**a third of the output** — and 90% is not an absurd figure for a new
supplier's early lots.

## 4. This is not a mobile SoC

**173 W TDP through the interposer topside.** A phone SoC is 5–15 W; this is
~17× that. "SoC" here means an appliance or a small server node, not a handset.
That distinction determines what the customer does with it and what cooling
they must design around.

## 5. Both options are SoCs

| Memory | Bandwidth | tok/s | Package | Supply |
|---|---|---|---|---|
| **HBM3e 6 × 24 GB** | 7.2 TB/s | **3,420** | CoWoS-class, 2-reticle | sold out 2026; allocation years ahead |
| LPDDR5X 8 ch | 0.5 TB/s | 243 | standard BGA, no interposer | commodity, off the shelf |

**The customer experience is identical: mount a package.** The difference is
entirely in what *we* must be able to procure.

## 6. What the SoC decision settles

1. **SoC form factor does NOT make HBM procurement easier.** It relocates the
   hard part to us. Budget for it explicitly, in money and in lead time.
2. **The project gains a 2.5D packaging workstream** — interposer design,
   stitching or silicon bridges, thermal, known-good-die/stack test — that does
   not exist at all today. **That is a schedule item larger than the RTL.**

## 7. What it buys, and what it does not

**Buys:** 3,420 tok/s on a 38B MoE — 90% of B300 — in a single package the
customer treats as a component. If the target market is an appliance with a
fixed BOM, that is a strong product.

**Does not buy:** anything on compute. The 5.1× TOPS gap (1,372 vs 7,000 TFLOPS
FP8) remains, and it binds on prefill and image generation once bandwidth stops
binding.

**Does not buy:** software. That caveat is unchanged and is still the largest
single risk in the project.

## 8. Recommendation

The SoC framing is a good instinct — it is the right product shape for an
appliance. But it should be adopted **with eyes open on procurement**, and the
decision sequence matters:

1. **Secure CoWoS and HBM allocation first.** Everything else — RTL, packaging,
   toolchain — is wasted work if the memory never arrives. This is a
   business development task with a multi-year lead time, and it should start
   before or alongside the RTL.
2. **Then commit the package.** An interposer is a long-lead custom part; a
   wrong floorplan is a respin of the most expensive item in the BOM.
3. **Then tape out.** By that point the memory contract and the floorplan are
   both fixed, and D10 is closed by circumstance rather than by preference.

If allocation cannot be secured, LPDDR5X remains the fallback at 243 tok/s —
still above the 200 target, still 2.9× cheaper per token, and buildable on a
standard BGA flow with no new partners.
