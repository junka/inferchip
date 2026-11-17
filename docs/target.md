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
| **decode, batch 1** | **1,920** | **2.88** | **1** |
| decode, batch 32 | 1,920 | 2.88 | 1 |
| prefill 256 | 1,026 | 1.54 | 2 |
| prefill 1560 | 266 | 0.40 | 13 |

> **These doubled.** The figures above were 962 / 513 / 133 until the tile
> period was corrected. `model/l2.py` divided one k-block of traffic by
> `k_block + 2*side - 1`, the cost of a k-block that pays a full systolic fill
> **and** drain. The feeder does not pay that: buffers are triple-buffered, so
> k-block *i+1*'s fill overlaps k-block *i*'s drain and only the first fill of a
> tile is exposed — the gapless reduction `rtl/tile_sram.sv` implements. At
> S=128, k_block=256 the true period is 256, not 511, so every rate here was
> **half** what the interconnect must carry.
>
> Cross-checked against RTL: one tile at S=8/K_BLOCK=32/N_KB=3 measured 147
> cycles against a gapless 111 + first-block fill 32 + 4 handshake.

At decode there is **one** m-tile, so every weight byte crosses L2→L1 once per
token. L2 demand is **7× higher at decode than at prefill** — the opposite of
the intuition that streaming workloads are the easy case.

**Is 2.88 TB/s buildable?** 1,920 B/cycle across 18 mm² of L2 is
107 B/cycle/mm². An A100 L2 runs near 140, so this is **1.3× below a shipping
part** — tight, not comfortable. It needs roughly 240 64-bit banks, not the 120
this section previously estimated, and port area scales with them: 14–20 mm² on
top of 18 mm² of storage rather than 7–10.

At int8 with a K-split of 2 the rate doubles again to 3,840 B/cycle — **152% of
an A100's L2 density — so R=2 is not buildable in int8 at this design point.**
That is a change to the previous conclusion, which held R=2 to be "tight but
feasible" on the halved numbers.

**4-bit moves this to 80.8%, not 76.0%.** The estimate that 4-bit + R=2 lands at
int8-R=1's headroom counts weight bits only; an MX block also needs a stored
exponent, 0.25 bits/element. It cannot be derived at the loader — `make
fp4-exp-ded` shows two blocks a power of two apart quantise to identical codes.
80.8% still fits, so the conclusion holds, but the margin is 4.8 points thinner
than stated. See `docs/hbm4-design-point.md` §1e.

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
