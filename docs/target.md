# Single-stream 200 tok/s

`make tps` — `model/throughput_target.py`, `tests/test_throughput_target.py`.

**Requirement (2026-11-12): 200+ tok/s single-stream.**

Single-stream is a *per-user latency* target, so batching is not an answer to
it — batching raises aggregate tokens/s and leaves each stream's latency
unchanged. Everything below raises the single-stream rate.

---

## 1. The budget

Decode reads the active parameter set once per token:

```
tok/s = DRAM bandwidth / active bytes per token
```

| | |
|---|---|
| active params | 4.21 B |
| bytes per token @4 bit | **2.106 GB** |
| tok/s at 256 GB/s | **122** |
| 200 tok/s needs | **421 GB/s** |
| or a budget of | **1.280 GB/token** |

There are four ways to move that equation, and they compose.

## 2. Route A — more bandwidth

| GB/s | Channels | Pins | PHY mm² | Die mm² | Memory W | Total W | tok/s |
|---|---|---|---|---|---|---|---|
| 256 | 4 | 256 | 16.2 | 327 | 18.4 | 113 | 122 |
| 384 | 6 | 384 | 21.8 | 332 | 27.6 | 123 | 182 |
| **512** | **8** | **512** | **27.4** | **338** | **36.8** | **132** | **243** |
| 682 | 10 | 640 | 33.0 | 343 | 49.0 | 145 | 324 |

**512 GB/s costs +11 mm² of die and +19 W, and clears the target at 243 tok/s.**
Capacity stays 128 GB — 8 channels × 16 GB is well under the 32 GB JEDEC cap —
so this is purely a bandwidth purchase, not a capacity one.

TDP at 512 GB/s is ~173 W (burst ~305 W), inside the 300 W budget.

## 3. Route B — fewer bytes per token

Two sub-routes, both of which change the *model*, not the machine:

**B1, lower precision:**

| Bits | GB/token | tok/s @256 GB/s |
|---|---|---|
| 4.0 (fp4) | 2.106 | 122 |
| 3.5 | 1.842 | 139 |
| 3.0 | 1.579 | 162 |
| 2.5 | 1.316 | **195** |

Needs ~2.5 bit to reach the target on the current interface — past where
40B-class quantisation is proven.

**B2, fewer experts:**

| top_k | GB/token | tok/s |
|---|---|---|
| 8 | 2.106 | 122 |
| 6 | 1.579 | 162 |
| 4 | 1.053 | **243** |
| 2 | 0.526 | 486 |

top-4 reaches 243 tok/s on today's interface, but top-4 on a 128-expert model
is a *different, weaker model*. This is a model decision, not an optimisation.

## 4. Route C — more tokens per weight pass

Speculative decoding: verify `k` draft tokens against one forward pass and
accept the longest correct prefix. Tokens per weight read is `1 + αk`.

| k | Accept | Tokens/read | tok/s @256 GB/s |
|---|---|---|---|
| 4 | 50% | 3.0 | 365 |
| 8 | 50% | 5.0 | **608** |
| 8 | 70% | 6.6 | 802 |
| 8 | 90% | 8.2 | 997 |
| 16 | 50% | 9.0 | 1,094 |

**The only route that costs no silicon, and the largest headroom.** It needs a
draft model, and acceptance is workload-dependent — high for code and structured
output, lower for open prose. Plan for the pessimistic column.

> **A target that depends entirely on acceptance is not a hardware guarantee.**
> That is why this route should be assumed by software but must not be the only
> answer.

## 5. Recommendation

**Build 512 GB/s.** It is the honest hardware baseline:

| | |
|---|---|
| die | 327 → 338 mm² (+11) |
| TDP | 154 → 173 W |
| single-stream | 122 → **243 tok/s** |
| accuracy risk | none |
| also helps | prefill and image generation |

Assume software takes it past 200 with speculative decoding — the routes
compose, so 512 GB/s + k=8 at 50% acceptance is ~1,200 tok/s.

If 512 GB/s is unaffordable in pins, the next stop is 682 GB/s (10 channels,
324 tok/s). **Not more MACs:** decode uses 0.1% of the compute.

## 6. A correction this analysis forced

Every earlier section of this project quoted L2 read demand of **133 B/cycle**.
That is the **prefill** figure — at m=1560 there are 13 m-tiles, so the weight
slice is amortised across them.

| Scenario | B/cycle | TB/s | m_tiles |
|---|---|---|---|
| **decode, batch 1** | **962** | **1.44** | **1** |
| decode, batch 32 | 962 | 1.44 | 1 |
| prefill 256 | 513 | 0.77 | 2 |
| prefill 1560 | 133 | 0.20 | 13 |

At decode there is **one** m-tile, so every weight byte crosses L2→L1 once per
token. L2 demand is **7× higher at decode than at prefill** — the opposite of
the intuition that streaming workloads are the easy case.

**Is 1.44 TB/s buildable?** 962 B/cycle across 18 mm² of L2 is
53 B/cycle/mm². An A100 L2 runs near 140, so this is **2.6× below a shipping
part** — feasible, needing roughly 120 64-bit banks. Port area is 7–10 mm² on
top of 18 mm² of storage: heavy overhead, but buildable.

The binding issue is not L2's port count. It is that **at batch 1 L2 buys no
bandwidth at all** — each weight byte is read exactly once, so L2 hides latency
and amplifies nothing. That is why the tok/s number is pinned to DRAM bandwidth
and cannot be rescued by adding on-die SRAM.

## 7. What this changes

- **DRAM interface: 256 → 512 GB/s.** D2 in the open-decisions log, now closed.
- **Die: 359 → 372 mm²** (+13, including the wider PHY).
- **TDP: 154 → 173 W.** **Burst: 286 → 305 W — this now exceeds the 300 W
  ceiling.** TDP is fine; the transient peak is not, and the throttle policy
  has to cap it. At 256 GB/s the burst had 14 W of headroom; at 512 GB/s the
  margin is gone.
- **Image generation flips from bandwidth- to compute-bound.** At 256 GB/s the
  DiT took 2.05 s of bandwidth against 1.91 s of compute, which is why the
  array was "pinned" at the crossover and buying TOPS stopped helping. At
  512 GB/s the bandwidth time halves to 1.02 s, so compute binds again — and
  **more TOPS now does make images faster**. The old "do not grow the array"
  conclusion was a consequence of the narrow interface and no longer holds.
- **L2 must sustain 1.44 TB/s at decode**, not the 0.20 TB/s previously quoted.
  Its banking spec is 7× larger than every earlier document assumed.
- **Decode uses 0.1% of the MACs.** Adding compute cannot help the tok/s
  target; compute is for prefill and image generation.

### The burst-power caveat

| Bandwidth | TDP | Burst | vs 300 W |
|---|---|---|---|
| 256 GB/s | 154 W | 286 W | ok |
| 384 GB/s | 164 W | 296 W | ok |
| **512 GB/s** | **173 W** | **305 W** | **over** |

305 W is a transient peak, and the design has always required a throttle
policy for burst. But it is 5 W past the stated ceiling rather than under it,
and the previous configuration had margin. If 300 W is a hard limit rather
than a design target, 384 GB/s (182 tok/s) is the choice that respects it —
just below the 200 target, so it would lean on speculative decoding.
