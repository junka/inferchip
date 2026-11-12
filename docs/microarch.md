# Microarchitecture v0.1 — the first real design decision

This is the document that decides what gets built. It is deliberately short:
only the decisions that are expensive to reverse.

## 0. The shape of the problem

From `docs/budget.md`: decode is AI≈2 (bandwidth-bound), prefill is AI≈983
(compute-bound). One datapath cannot win both. So the part has:

```
        ┌──────────────────────────────────────────────────────┐
        │               128 MB SRAM (partitioned)              │
        └───────┬──────────────────────┬───────────────────────┘
                │                      │
     ┌──────────▼─────────┐   ┌────────▼──────────┐
     │  GEMM array        │   │  GEMV / MoE engine│
     │  (prefill, DiT)    │   │  (decode path)    │
     │  tall-skinny OK    │   │  bandwidth-first  │
     └──────────┬─────────┘   └────────┬──────────┘
                │                      │
        ┌───────▼──────────────────────▼───────┐
        │      shared DRAM interface           │
        │   LPDDR5X, 256-bit, 256 GB/s class   │
        └──────────────────────────────────────┘
```

Both engines feed from the same SRAM and the same DRAM controller. The RISC-V
complex issues commands and runs the expert scheduler; it does not do math.

## 1. Tensor array (the compute path)

**Decision D4 — array shape.** Proposed:

| Parameter | Value | Why |
|---|---|---|
| Systolic array | **128 × 128** INT8 MACs | 16,384 MACs; at 1.5 GHz = 16,384 × 1.5e9 × 2 = **49 TOPS/array** |
| Arrays per die | **20** | 20 × 49 = **~1.0 POPS** INT8 dense |
| Clock | 1.5 GHz | N5 easily; power is the limit, not frequency |
| Precision | INT8/FP8 native, FP4 by 2-pass or native | see §1.2 |
| Accumulator | 32-bit int / 32-bit float per column | int32 exact for K ≤ 2^23 |

**~1.0 POPS at 20 arrays** is within reach of the 874-TOPS requirement with
margin, and the array count is the knob you turn after synthesis.

> Sanity check: a 128×128 INT8 array ≈ 0.5 mm² in N5 at ~60% utilisation.
> 20 of them ≈ 10-12 mm² of MACs. Real die is 100–200 mm² once SRAM and I/O are in.
> If your area budget says otherwise, you are wrong about the area budget.

### 1.1 Why systolic

Weight-stationary systolic (output-stationary is the alternative) maps directly
onto GEMM with W as (N,K) — the same layout the golden model uses. Data flows
left→right for activations, top→bottom for weights, and the accumulate stays in
place. This is the simplest correct thing and the best understood.

### 1.2 FP4 — native or 2-pass?

Two options:

- **Native FP4 MAC** (2× the INT8 rate): best performance, needs a 4-bit
  multiplier and a 4-bit-weight SRAM read path; more verification work.
- **FP4 as 2× INT4 with shared exponents** (decompose MXFP4 into int4 pairs):
  reuses the INT8 array; ~1.6–1.8× effective speedup instead of 2×; much less
  new RTL.

**Recommendation for v1: 2-pass INT4.** Ship the part, then add native FP4 in
v2 if the market demands it. This alone removes months of verification.

## 2. GEMV / MoE engine (the decode path)

The hard part. At batch 1 the tensor array is 99.7% idle; decode is a memory
problem with a tiny amount of arithmetic attached.

Requirements:

1. **Stream weights at line rate.** 180 GB/s ÷ 1.5 GHz = 120 B/cycle. Easy for
   the DRAM interface, hard for the on-die interconnect — plan a 256-bit-wide
   path from DRAM into the GEMV engine.
2. **Expert prefetch.** The router for layer L+1 is computed while layer L's
   MoE executes. The scheduler predicts the top-k experts and issues DRAM
   prefetches into a dedicated SRAM region. Without this, decode bandwidth
   roughly doubles (scattered 4-bit reads).
3. **Small MAC count.** 128–256 INT8 MACs is plenty; more is waste. The win is
   in byte efficiency, not FLOPs.

## 3. Memory hierarchy

| Level | Size | Role |
|---|---|---|
| Registers | per-array | accumulator |
| Array-local SRAM | 64–256 KB × 32 | weight tile + activation tile |
| Shared L2 SRAM | **64–128 MB** | weight staging, KV slice, expert gather buffers |
| DRAM | 24–48 GB LPDDR5X | weights + full KV |

The 64 MB L2 is ~40% of die area in N5 and ~half the cost. It is the single
largest cost line item after the DRAM PHY. Do not gold-plate it.

## 4. Control and dataflow (v1 ISA-level)

```
for layer in graph:
    if phase == prefill:  dispatch_GEMM(tile -> 32 arrays, K-split)
    else:                 dispatch_GEMV(weights -> 1 GEMV engine, batched)
    if layer is MoE:      prefetch(next_layer.topk_experts)
    sync()
```

The compiler decides phase per kernel; the hardware exposes both engines.
`docs/isa.md` (to write) freezes the command encoding.

## 5. What is *not* in v1

- No sparse-structured 2:4 (add in v2; it halves effective MACs for free at the
  cost of a re-quantisation step).
- No on-die HBM.
- No multi-die.
- No transformer-specific hard-wired blocks (attention is emitted as GEMMs;
  softmax runs on a vector unit). Hard-wiring attention is how you become
  obsolete in 18 months.

## 6. Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| Expert scatter kills decode bandwidth | high | prefetch engine, measured on FPGA before tape-out |
| FP4 quality unacceptable for DiT | medium | FP8 fallback path; accuracy study in `model/` first |
| SRAM too big → yield/cost | medium | 64 MB floor; prove 32 MB works in sim |
| Verification escapes to silicon | high | bit-exact golden model + cocotb from day 1 |
| Open EDA cannot close N5 | high | Phase C Sky130 flow first, commercial tools for Phase D |
