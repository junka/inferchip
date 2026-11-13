# Buy or build: what is yours in an HBM package

`make buy` — `model/buy_or_build.py`, `tests/test_buy_or_build.py`.

**The question contains a category error, and it is the most expensive one
available to this project.**

There are four dies in the package and you own exactly one:

| Die | Owner | Process | Role |
|---|---|---|---|
| **compute die** | **you** | N5 / N6 | systolic array, L2, DMA, control — **the only die you tape out** |
| HBM DRAM dies | DRAM vendor | DRAM | 16 stacked dies per stack; nobody designs their own DRAM |
| HBM base die | DRAM vendor | **logic** (HBM4+) | TSV routing + PHY; can host customer logic since HBM4 |
| interposer | foundry / OSAT | silicon or organic | CoWoS-class; you define the floorplan, they build it |

**HBM is always purchased.** No version of this project fabricates DRAM, and
no version has the DRAM vendor build your compute logic. "Build it into the
logic die" is not one option among several — it describes a different product.

---

## 1. HBM4 changed something real, and it does not apply to us

Under HBM3e the base die was a DRAM-process part doing TSV routing and test.
**HBM4 moved it to a logic process**, which means the bottom of the stack can
host real compute. Vendors now market "custom HBM" where the customer supplies
base-die RTL.

That is a genuine architectural opening — and it is a hyperscaler play:

| | |
|---|---|
| Technically possible | yes, since HBM4 |
| Who gets it | customers with multi-million-unit commitments |
| Our volume | thousands of units in year one |
| Verdict | **not commercially available to us in this product cycle** |
| What it would buy | in-stack compute, shorter wires, lower energy per bit |

The last row is the argument that kills it: **the compute die already exists
and does the same job better at N5.** A custom base die would put logic on a
DRAM vendor's process, at lower density and higher cost, to solve a problem we
have already solved.

## 2. The PHY is small, and that is a trap

| | |
|---|---|
| 4 × 2048-bit PHY at N5 | ~1.4 mm² each = **5.6 mm²** |
| As a fraction of the 338 mm² die | **1.7%** |

If area were the obstacle, this would be trivial. **It is not.** An 8 Gbit/s/pin
SerDes PHY is analogue: it needs silicon characterisation, corner data, and
2–3 years to develop. No first-time team builds one.

**This is the single hard dependency in the entire design**, and it is the same
one the spec already flagged for LPDDR5X (`docs/spec-v0.1.md` §6).

## 3. What is actually licensable

| Item | Option | Cost | Note |
|---|---|---|---|
| **HBM4 PHY** | licence from a PHY vendor | $$$ + per-unit royalty | **analogue; 2–3 years if built in-house. The hard dependency.** |
| HBM4 controller | licence, or write it | $$ licence / months of RTL | **digital; writable by this team. The PHY is not.** |
| Custom HBM base die | vendor programme | NRE + huge volume | hyperscaler-only |
| Interposer / CoWoS | foundry / OSAT service | per-unit, allocation-gated | you design the floorplan; they build and assemble |
| HBM stacks | purchase | ~$80/GB, allocation-gated | **always purchased. No build option.** |

The PHY/controller split is the useful line: **the digital half is yours to
write, the analogue half is not.** That is a normal division for a fabless
startup and it is not a compromise on the interesting work.

## 4. So the answer

**Purchase. All of it: stacks, interposer service, PHY licence.** You design
and tape out exactly one die — the compute die — and it talks to HBM through a
licensed PHY.

**The one thing this project cannot do is remain "no purchased IP".** A DRAM
PHY is an exception the spec already records: it is not where your value is,
everyone buys one, and building one is a multi-year analogue project.

## 5. If "no IP" is a hard constraint

Then the correct conclusion is not "build the PHY". It is that **this product
shape requires an IP exception**, and that decision should be made explicitly
now rather than discovered during integration.

The honest options, in order of how much the no-IP rule is relaxed:

| Relaxation | What it buys | What it costs |
|---|---|---|
| Licence the DRAM PHY only | the whole product | $$$ + royalty; the one unavoidable exception |
| Also licence the controller | faster bring-up | $$; saves months of digital RTL |
| Keep "no IP" strictly | nothing — there is no product | — |

The middle row is a judgement call. The top row is not: **without a licensed
DRAM PHY there is no HBM and no LPDDR5X interface, and therefore no product.**
This has been true since the first design decision; it is worth stating in the
same breath as the memory fork so it is not mistaken for a later detail.
