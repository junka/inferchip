# Prefill and image generation at the HBM4E design point

`make prefill` — `model/prefill_check.py`, `tests/test_prefill_check.py`.

Decode is settled: **accept 910 tok/s single-stream**, position on batch
throughput. That leaves the two compute-bound workloads, and they had never
been re-derived at the new design point.

Both are fine. Two numbers in them were wrong.

---

## 1. Prefill TTFT

| Prompt | GEMM | Attention | Total | vs 500 ms |
|---|---|---|---|---|
| 512 | 8.8 ms | 0.1 ms | 8.9 ms | OK |
| 1,024 | 10.0 ms | 0.5 ms | 10.5 ms | OK |
| 2,048 | 13.9 ms | 2.0 ms | 15.9 ms | OK |
| **4,096** | **26.2 ms** | **8.0 ms** | **34.2 ms** | **OK, 15× margin** |

**Two corrections.**

**Attention was missing.** Every earlier prefill figure in this project was
GEMM-only. Attention over a 4k prompt is another 6.6 TFLOP — **17% of the
total**. At 1k it is only 4.9%; the share grows as T², so it matters more the
longer the prompt.

**`prefill_attention_flops` defaulted to the context window, not the prompt.**
A causal pass over T tokens has KV length T, not `ctx`. With the default
`ctx=8192` and a 4096-token prompt, the attention cost was overstated 2×.

Neither changes a decision — the target survives with a 15× margin — but both
would have been wrong numbers in a spec.

> **Attention time is an estimate**, costed as MACs at 60% array utilisation.
> It is not a plain GEMM: there is a softmax between the two products and the
> tiles are narrow. Unlike the GEMMs, this has never been simulated.

## 2. Image generation

| | |
|---|---|
| Steps | 28 |
| FLOPs | 786.6 T |
| Compute time | **1.91 s** (at 30% array utilisation) |
| DRAM bytes | 367 GB |
| Bandwidth time | 0.045 s |
| **Bound by** | **compute** |
| Image latency | **1.91 s** |

At 512 GB/s this workload was compute-bound at 1.91 s with the bandwidth side
at 1.02 s — nearly level, which is why the array size was once called
"pinned". **At 8.2 TB/s the bandwidth side collapses to 45 ms**, so compute
binds hard and **more TOPS would now cut image latency directly.** That
reverses the LPDDR-era conclusion.

> **Two wrong numbers here, both caught by comparing against `latency.py`.**
> The first draft used 80% array utilisation and got 0.71 s — inventing a
> second, more optimistic model for a quantity that already had a calibrated
> one. The second hardcoded 6.4 GB/step of DRAM traffic, which is the
> per-latent-frame figure from `cycles_report`, not per-step traffic; the real
> number is 367 GB per image. Both now come from `latency.py`.

## 3. The design point, in one table

| Workload | Time | Bound by | Target | Status |
|---|---|---|---|---|
| Decode, single-stream | 910 tok/s | **array** | ≥ 200 tok/s | met |
| Decode, batch 4 | 3,898 tok/s | DRAM (saturated) | — | good |
| Prefill 4k | 34 ms | array (dense GEMM) | ≤ 500 ms | **15× margin** |
| Image (28 steps) | 1.91 s | **array** | ≤ 3 s | met |

**The design point is coherent.** Decode is settled by the decision to accept
910 single-stream; the other two workloads are compute-bound and comfortably
inside their targets.

## 4. What is actually still open

Only the question already recorded in `docs/hbm4-design-point.md` §5: whether
a **GEMV datapath** is worth building to lift single-stream decode above 910
tok/s.

Everything else has a number and a verdict. The next piece of work should be
either that decision, or moving from model to RTL — the design no longer needs
more analysis to be coherent, it needs implementation.
