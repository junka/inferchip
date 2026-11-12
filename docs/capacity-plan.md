# Device DRAM: 128 GB (provisional)

`make capacity` — `model/capacity_plan.py`, `tests/test_capacity_plan.py`.

**Decided 2026-11-12: 128 GB.** Provisional — to be revisited when the
larger-model target is named.

Why 128 GB is a clean stopping point, and more importantly what it does *not*
buy.

---

## 1. Why 128 GB costs nothing

The interface was sized for bandwidth, not capacity: 256 GB/s → a 256-bit
LPDDR5X interface → 4 channels. A JEDEC channel tops out at 32 GB, so:

**4 channels × 32 GB = 128 GB.**

The capacity happens to fill the existing pin count exactly.

| | |
|---|---|
| 4 channels × 32 GB | **128 GB capacity** |
| 4 channels × 68.3 GB/s | 273 GB/s raw; the model plans on 256 |
| Going to 129 GB | forces a 5th channel: +64 pins, +2.8 mm² of PHY |

So this decision costs **no new pins and no PHY area**. The next one does.

> The 273 vs 256 GB/s gap is deliberate conservatism, not a discrepancy: the
> model plans ~6% below what the pins can do, and every decode rate below is
> correspondingly pessimistic. That is the safe direction.

Resolves **D8** (the 24 GB shortfall of 3.3 GB).

## 2. What fits

| Precision | Max parameters |
|---|---|
| 4 bit | 256 B |
| 6 bit | 171 B |
| 8 bit | 128 B |

This design (38.2 B) fits at any of them, with room for KV.

## 3. Capacity decides what fits; bandwidth decides what runs

This is the part that matters, and it is where a capacity decision is most often
misread. Decode reads the **active** parameter set once per token:

```
tokens/s = DRAM bandwidth / active bytes per token
```

That formula contains no capacity term.

| Model | Total | Active | Fits 128 GB | tok/s @256 GB/s | Usable? |
|---|---|---|---|---|---|
| 38B MoE (this design) | 38B | 4.2B | yes | 121.6 | yes |
| 70B dense | 70B | 70B | yes | 7.3 | no |
| 70B MoE | 70B | 12B | yes | 42.7 | yes |
| 128B dense | 128B | 128B | **yes** | **4.0** | **no** |
| 128B MoE | 128B | 20B | yes | 25.6 | yes |
| 256B MoE | 256B | 20B | yes | 25.6 | yes |
| 400B MoE | 400B | 20B | **no** | 25.6 | capacity-bound |
| 400B dense | 400B | 400B | no | 1.3 | no |

**Read the 128B dense row: it fits in 128 GB and runs at 4 tok/s.** The capacity
is there; the bandwidth is not. No amount of DRAM capacity fixes that — only
MoE (fewer active params) or more bandwidth (more channels, more pins).

## 4. MoE is the only way to use the capacity well

Total parameters grow while active parameters stay roughly flat, so the decode
rate holds as the model gets bigger. 128B MoE and 256B MoE with 20B active both
run at 25.6 tok/s — the only difference is whether the weights fit.

**That is what the extra capacity actually buys**, and it is why the capacity
plan and the MoE story are the same plan. A dense-model roadmap would make
128 GB pointless: no dense model that needs 128 GB can run at a usable rate on
256 GB/s.

> **One thing that could have gone the other way, and did not:** MoE scatters a
> token's reads over `n_layers × top_k` = **384 separate DRAM regions**. If each
> region were small, that would cost real bandwidth (row activates, no burst
> reuse). Each is **2.95 MB**, ~2,880× a 1 KB DRAM page, so the scatter costs
> address setup and not burst efficiency. It fails the other way in models with many
> tiny experts; this shape is fine.

## 5. Capacity buys context — but not fast context

Weights and KV share the same 128 GB.

| Context | KV GB | Total GB | Fits | tok/s |
|---|---|---|---|---|
| 8k | 0.81 | 39.0 | yes | 51.0 |
| 32k | 3.22 | 41.4 | yes | 34.4 |
| 128k | 12.88 | 51.1 | yes | 15.0 |
| 256k | 25.77 | 63.9 | yes | 8.5 |
| 512k | 51.54 | 89.7 | yes | 4.6 |
| 1M | 103.08 | 141.2 | **no** | — |

The tok/s column is the cost that gets forgotten: **attention reads the whole KV
cache every token**, so decode slows as context fills. At 128k it is already
down to 15 tok/s. At 1M the working set does not fit at all (103 GB of KV plus
38 GB of weights = 141 GB).

**Capacity makes long context possible; it does not make it fast.**

## 6. What 128 GB does not change

1. **Bandwidth is still the wall past ~128B dense.** Going beyond 256 GB/s means
   more channels (pins, PHY area) or a different memory type (HBM: interposer).
2. **MoE support is a scheduler problem.** The expert-gather pattern decides
   whether the extra capacity is usable; that scheduler model does not exist.
3. **KV and weights share the budget.** They must be planned together, not sized
   independently — §5 is the joint constraint.

## 7. Revisit trigger

When the larger-model target is named. 128 GB buys room for MoE and for context;
it does not buy speed. If the target turns out to be a dense model above ~100B,
the answer is not more capacity — it is more bandwidth, i.e. a different DRAM
interface, and that decision has to precede the package.
