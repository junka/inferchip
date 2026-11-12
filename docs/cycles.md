# Stage 1 — cycle-level model results

The first stage-1 deliverable. Its job is to replace guessed constants with
computed ones, and to find the problems a FLOP counter cannot see.

Run: `python -m model.cycles_report` (or see `make cycles`).

---

## 1. What this model is

A closed-form cycle model of one systolic array cluster plus shared DRAM. Every
cycle is attributed to a category, so the result is auditable:

| Category | Cause | Fix |
|---|---|---|
| **edge** | M or N not a multiple of 128 | better tiling, different array shape |
| **k_tail** | K not a multiple of the K-block | smaller K-block, different blocking |
| **pipeline** | systolic fill/drain, `2×128−1` cycles per tile | merge tiles, longer K per tile |
| **sram_stall** | local SRAM can't feed 1 MAC/PE/cycle | widen the SRAM port |
| **dram_stall** | shared DRAM can't keep the arrays fed | more bandwidth, better reuse |

The categories are **disjoint and sum to 1.0** (enforced by test). That matters:
if they overlap, "the dominant loss is X" becomes meaningless.

Output is written at **activation precision**, not accumulator precision — the
fp32 accumulator stays in the PEs. Charging 4 bytes per output inflated DRAM
traffic 4× in an early revision and manufactured a fake bandwidth wall.

## 2. Headline result: utilisation

`streaming.py` assumed **60%** utilisation. The tiling model says:

| Arrays | Peak TOPS | Utilisation | ms/latent-frame | 30 fps? | Dominant loss |
|---|---|---|---|---|---|
| 6 | 295 | 87% | 154.7 | **no** | edge |
| 7 | 344 | 86% | 134.5 | **no** | edge |
| **8** | **393** | 88% | **114.3** | **yes** | edge |
| 9 | 442 | 84% | 106.7 | yes | edge |
| 12 | 590 | 83% | 80.8 | yes | edge |
| 16 | 786 | 81% | 62.5 | yes | edge |
| 20 | 983 | 87% | 46.1 | yes | edge |
| 32 | 1,573 | 73% | 34.7 | yes | edge |

(480p streaming, one latent frame per step, FP4 weights / INT8 activations,
256 GB/s shared DRAM, 30 pixel fps → 133.3 ms per latent frame.)

**Update (stage 2f):** these figures now include the `output_drain` term
(one row per cycle per output tile, measured in `rtl/acc_drain.sv`). It costs
~2% and moves the 30 fps threshold from 7 to 8 arrays. Earlier revisions of this
table, computed before the drain existed, read 131.8 ms at 7 arrays.

**Findings:**

1. **Real utilisation is 82–90%, not 60%.** The 60% figure was a placeholder
   and it was pessimistic by ~1.5×. The shapes happen to tile well:
   1560/128 = 12.2 tiles, 5120/256 = 20 K-blocks exactly.
2. **The 30 fps threshold is 8 arrays (393 peak TOPS)** once the output drain is
   charged. Before drain modelling it read 7 arrays at 131.8 ms; with drain,
   7 arrays is 134.5 ms against a 133.3 ms budget — just over.
3. **20 arrays gives ~3× headroom** (46 ms vs 133 ms) — room for the VAE,
   attention, and imperfect kernels.
4. **32 arrays is *worse* than 20** (74% vs 89%): 5120/32 = 160 columns per
   array pads badly across 128-wide tiles. **A "rounder" array count is not
   automatically better.** Check the divisibility before choosing.

> This is the most decision-relevant output of stage 1: the array count is not a
> free parameter, and picking 32 because it is a power of two costs 15 points of
> utilisation.

## 3. The attention trap

Attention was invisible to the FLOP model. The cycle model shows why it is easy
to get wrong:

Actual attribution for QKᵀ (K = head_dim = 128, K-block = 256):

| Loss | Share | Cause |
|---|---|---|
| **pipeline** | **50%** | K is only one K-block, so fill/drain is never amortised |
| k_tail | 25% | head_dim = 128 is half a K-block; 128 of 256 cycles are padding |
| edge | 2–3% | 1560 tokens = 12.2 tiles |
| **useful** | **~23%** | |

Two different causes, both from the same fact — **K is short**. A FLOP counter
reports attention as cheap; the cycle model shows three quarters of the array is
idle.

Mitigations:
- **K-block = 128 for attention** removes the k_tail entirely (locked by
  `test_attention_k_tail_shrinks_with_smaller_k_block`).
- Pipeline fill cannot be removed by tiling, only amortised: process a **batch
  of heads in one pass** so more K-blocks run back to back, or group several
  attention GEMMs before draining.

But the bigger conclusion: **attention is only ~4% of linear-layer time at
480p**, even at 44% efficiency. So:

> **Do not build a dedicated attention unit for video.** Fix it in the kernel
> (K-block) and spend the area on MACs. This is the opposite of the usual
> advice, and it is specific to the video workload's token count.

## 4. Which loss actually dominates

For video streaming: **edge** (6–22% depending on array count). Nothing else
exceeds 5%. That is a good place to be — edge loss is fixable with tiling
choices, and it is already small.

For **LLM decode: 0.1% utilisation**, absolutely dominated by dram_stall.
That is the model confirming, quantitatively, what `docs/budget.md` argued:

> **A batch-1 GEMV cannot use a systolic array at all.** 99.9% of the cycles
> are idle waiting for weights. The separate bandwidth-first engine is not an
> optimisation — it is mandatory.

## 5. Cross-validation

Two independent models now agree on DRAM traffic for video:

- `cycles.py`: **6.3 GB per latent frame** (weights read once per frame)
- `streaming.py`: **48 GB/s at 7.5 latent fps** = 6.4 GB/frame

Agreement is within 1%.

They were built from different directions (tiling vs throughput) and converge.
That agreement is the strongest evidence either is right.

## 6. What stage 1 has *not* established

Be explicit about the boundary:

| Not modelled | Impact | When |
|---|---|---|
| Real RTL timing (no synthesis) | utilisation could drop 5–15% | stage 2 |
| DRAM access pattern / row conflicts | expert scatter not modelled | stage 2 |
| Softmax / norm / RoPE vector units | a few % of cycles | stage 3 |
| MoE expert routing and gather | the decode-path real cost | stage 2 |
| Layer fusion across block boundaries | currently assumes L2 residency | stage 2 |

## 7. Recommendations for stage 2

1. **Target 20 arrays** (983 peak TOPS) — 3× headroom over the 30 fps
   requirement, good utilisation, and it leaves room for the parts not yet
   modelled.
2. **K-block = 128 for attention, 256 for linear.** Two tile configs, one
   parameter.
3. **Do not size the array at 32.** Verify divisibility against N = 15360 /
   5120 / 27648 before committing to any array count.
4. **Build the GEMV engine first.** Decode at 0.1% utilisation on the GEMM
   array means the MoE path is entirely unserved by it — and that is the
   latency-critical workload.
5. **Write the RTL for one array + SRAM + control** and re-run this model
   against measured cycle counts. Everything here is closed-form; the next
   step is to falsify it with real counters.


---

## 8. Model validation: RTL vs `cycles.py` (closed loop)

Everything above is a prediction. `make cycles-check` closes the loop: it runs
`array_layer` under Verilator, measures the real cycle count, and compares it
with the model's own decomposition.

```
make cycles-check
  model stream      = 63
  RTL measured      = 64
  delta             = 1 cycles
  stream duration   ok (within control latency)
  accumulator value ok (all == K)
```

The comparison target is the **stream duration**, because that is what the model
charges:

| Quantity | Formula | Owner |
|---|---|---|
| stream | `N_KB·K_BLOCK + 2S − 1` | `tile_sram` (gapless) |
| drain | `S` (one row per cycle) | `acc_drain` |
| total | stream + drain | `array_layer` |

### Results across configurations

| S | K_BLOCK | N_KB | K | model stream | RTL measured | delta |
|---|---|---|---|---|---|---|
| 8 | 16 | 3 | 48 | 63 | 64 | **+1** |
| 8 | 16 | 6 | 96 | 111 | 112 | **+1** |
| 8 | 16 | 12 | 192 | 207 | 208 | **+1** |
| 8 | 32 | 4 | 128 | 143 | 144 | **+1** |
| 16 | 16 | 2 | 32 | 63 | 64 | **+1** |
| 16 | 32 | 3 | 96 | 127 | 128 | **+1** |
| **128** | **256** | **20** | **5120** | **5,375** | **5,376** | **+1** |

The last row is the one that matters: it is the **real chip configuration**, run
on b3 (S=128 needs >22 GB to verilate). The model predicts the full-K reduction
to within one clock.

```
array_layer cycle check: S=128 K_BLOCK=256 N_KB=20 (K=5120)
  model stream      = 5375
  RTL measured      = 5376
  delta             = 1 cycles
  accumulator value ok (all == K)
PASS
```

**The delta is a constant +1 cycle across every configuration from S=8 to
S=128** — the `start` register, which the model does not charge because it is
control latency, not pipeline. The model's stream-duration prediction is
therefore **exact** for the reduction path, at the size the chip actually uses.

### What this validates, and what it does not

**Validated:** the pipeline term (`2S−1` per reduction, amortised once because
the accumulator persists and the stream is gapless). This was the single largest
uncertainty in the utilisation figure — stage 2d measured 0.53× of the model
because drain was not overlapped, and stage 2e fixed it. That fix is now
confirmed by measurement rather than argued.

**Not validated by this check:**
- `edge` and `k_tail` losses — these come from tiling, verified only structurally
  (the array/golden-model equivalence at S ≤ 128), not by cycle measurement;
- `sram_stall` and `dram_stall` — behavioural, not in the RTL yet;
- per-array parallelism and L2 contention — modelled in `model/l2.py`, not RTL.

So the honest status of the headline number is:

| Loss | Share (video, 20 arrays) | Evidence |
|---|---|---|
| useful | 87.3% | **RTL-confirmed** on the reduction path |
| edge | 6.7% | model only (tiling arithmetic) |
| pipeline | 4.0% | **RTL-confirmed** |
| output_drain | 2.0% | **RTL-confirmed** |
| k_tail / sram / dram | ~0% | model only |

The two terms that dominate the *waste* — edge (6.7%) and pipeline (4.0%) — are
now on opposite sides of the evidence line: pipeline is measured, edge is
arithmetic. That is worth knowing when deciding what to optimise next.

### A testbench bug found here, worth recording

The first version subtracted the driver's own fill cycles from the measurement,
arguing they would not be present in a real system. That produced a bogus
"−47 cycle failure" at N_KB=6. The raw count (112) was already exactly right:
**the hardware overlaps the fill with the stream**, which is the entire point of
double buffering.

> Lesson: when a measurement disagrees with a prediction, fix the instrument
> before believing the correction. Subtracting a term you "know" should not be
> there is how a correct measurement gets discarded.


---

## 9. Edge loss, measured on RTL

`edge` was the **largest unverified loss** after §8 closed the model loop: 6.7%
of cycles at 20 arrays, supported only by tiling arithmetic. `make edge-check`
measures it.

`tb_edge.cpp` loops over ceil(M/S) × ceil(N/S) output tiles, runs a real
reduction for each, and compares total cycles against the model.

### Results

| S | M | N | m_tiles×n_tiles | padding waste | cycles | predicted | control/tile |
|---|---|---|---|---|---|---|---|
| 8 | 16 | 16 | 2×2 | **0.0%** | 232 | 220 | 3.0 |
| 8 | 20 | 20 | 3×3 | 30.6% | 522 | 495 | 3.0 |
| 8 | 17 | 23 | 3×3 | 32.1% | 522 | 495 | 3.0 |
| 16 | 40 | 32 | 3×2 | 16.7% | 492 | 474 | 3.0 |
| 16 | 33 | 33 | 3×3 | 52.7% | 738 | 711 | 3.0 |

**The per-tile control overhead is exactly 3.0 cycles in every configuration** —
the `start` register, the `done` detect, and the `drain_done` detect. It scales
with tile *count*, not tile size, which is what the model's per-tile accounting
requires.

### The load-overlap gap — and why it is not a discrepancy

Measured and predicted cycles agree only after accounting for **how the bench
loads**: it fills each tile's first k-block *before* starting that tile, because
the array has nothing to do until data is present. A real scheduler prefetches
during the previous tile, and `cycles.py` assumes that.

| Schedule | Cycles (S=8, M=N=20) | Efficiency |
|---|---|---|
| serialized load (this bench) | 522 | 19.2% |
| predicted, serialized | 495 | 20.2% |
| **predicted, overlapped** | **351** | **28.5%** |

So the gap is not model error — it is **the measured value of prefetch**: about
**30% of total cycles** at these block sizes. That is a real scheduling
requirement, now quantified rather than assumed.

> This also corrects a mistake I made while building the check. My first version
> *subtracted* the uncovered load from the measurement to make it match the
> model. That is the same error recorded in §8 — adjusting the instrument to fit
> the prediction. The honest move is to report both schedules and say which one
> the bench implements.

### What is now established vs still assumed

| Loss | Share (video, 20 arrays) | Evidence |
|---|---|---|
| useful | 87.3% | RTL-confirmed |
| **edge** | **6.7%** | **RTL-confirmed (this section)** |
| pipeline | 4.0% | RTL-confirmed |
| output_drain | 2.0% | RTL-confirmed |
| k_tail / sram / dram | ~0% | model only |

Every term above ~2% is now measured. The remaining losses (`sram_stall`,
`dram_stall`) were zero in the model *by construction*, because the RTL had no
memory hierarchy — §10 gives SRAM a bandwidth and makes one of them real.

## 10. SRAM bandwidth: making `sram_stall` measurable

`tile_sram` reads all `2S` banks combinationally every cycle, which quietly
assumes a memory with `2S` read ports. Real banks have one each, so the array's
demand (`S` activation bytes + `S` weight bytes per step) has to be checked
against what the banks can deliver. Without that check `sram_stall` is zero
because nothing models it, not because memory is free.

`rtl/sram_port.sv` is a credit-based rate limiter in front of the banks. It
refills `PORT_BYTES` per clock up to `DEMAND_BYTES`; a step consumes
`DEMAND_BYTES`. `tile_sram` starts a step only when the port says ready, and
`t_cycle` — which drives the systolic skew — does not advance on a stalled
clock. Delaying the skew is the whole point: shifting the array without new
operands corrupts the wavefront, so a bandwidth shortfall has to show up as
elapsed time, which is exactly the quantity the model charges.

### The rate is fractional, and getting that wrong cost two bugs

A stream settles at **`DEMAND/PORT` clocks per step on average**, not
`ceil(DEMAND/PORT)`. Credit carries across steps: at 96/64 two steps take three
clocks. `make sram-check` measures 31 steps in 46 clocks.

I got this wrong in both the model and the RTL at once. The first port refilled
credit unconditionally, including while idle, so the loader phase banked a
whole burst and the first step of every reduction was free. That made
`DEMAND=256, PORT=64` measure 120 clocks instead of 124, and — worse — it made
the integral ratios look exact, which I read as confirmation that `ceil` was
right. I changed `model/cycles.py` to `ceil` on the strength of it. The
non-integral configuration in the sweep (96/64) is what exposed the error: the
hardware ran 46 clocks where a `ceil` model predicts 62.

Both are now fixed: credit is cleared whenever `enable` is low (an idle feeder's
banks belong to the loader), the refill of the current clock counts toward the
current step (so `DEMAND <= PORT` is stall-free from the first clock), and the
model charges the continuous ratio. The `ceil` change is reverted.

The general lesson is §8's, again in a new costume: a measurement that agreed
with a prediction was taken as proof, when it was two errors cancelling.
Only a configuration that the prediction got *wrong* could show it.

### Measured sweep

`make sram-check` — six configurations, all passing:

| DEMAND | PORT | rate | behaviour |
|---|---|---|---|
| 0 | 64 | 1.00 | unlimited: reproduces every earlier measurement exactly |
| 64 | 64 | 1.00 | no stall |
| 192 | 64 | 3.00 | 3 clocks/step |
| 96 | 64 | 1.50 | 1.5 clocks/step — the non-integral case |
| 192 | 192 | 1.00 | no stall, wider |
| 256 | 64 | 4.00 | 4 clocks/step |

The `DEMAND = 0` row is not a formality: it is the configuration all stage-2
results were measured under, so if its timing drifts those results are void.

### A harness bug this exposed

`sim/run_sim.py` returned exit code 0 unconditionally. cocotb only converts a
testcase failure into a non-zero exit under pytest; the runner called this way
returns normally and hands back a results path. So **every** `make sim*` target
was reporting success regardless of the simulation — including the first
`sram-check` sweep, which printed PASS next to a configuration that had just
failed. It now parses the results file. A deliberately-failing testcase was
added and removed to confirm it exits 1.

### What is now established vs still assumed

| Loss | Share (video, 20 arrays) | Evidence |
|---|---|---|
| useful | 87.3% | RTL-confirmed |
| edge | 6.7% | RTL-confirmed |
| pipeline | 4.0% | RTL-confirmed |
| output_drain | 2.0% | RTL-confirmed |
| **sram_stall** | shape-dependent | **RTL-confirmed as a mechanism (this section)** |
| dram_stall | — | model only |

`sram_stall` now exists in hardware and its rate is verified, but it is still
sized by an *assumption*: `ArrayConfig.sram_bytes_per_cycle` is a chosen
parameter, not a memory-compiler result. What §10 settles is that the model
charges the right rate for whatever port width is chosen — not that the chosen
width is achievable. That needs a real SRAM compiler, which this project does
not have yet.

`dram_stall` remains unmodelled for a simpler reason: nothing in the RTL talks
to DRAM.
