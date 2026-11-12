# Budget rationale — how each number in the spec is derived

Every figure here comes from `python -m model.budget`. This file explains *why*
the model is built the way it is, so you can defend or change each number.

## 1. Model sizing

### W1 — the 40B MoE

```
n_layers=48, d_model=2560, n_experts=128, top_k=8, expert_ffn=768, +1 shared
```

Per-layer params:
- attention (QKV + O): `d·(n_heads·head_dim) + 2·d·(n_kv_heads·head_dim) + (n_heads·head_dim)·d`
- experts: `128 · 3 · 2560 · 768`
- shared expert: `1 · 3 · 2560 · 768`
- router: `2560 · 128`

Total → **38.2B**; active per token (top-8 + shared + attention + router) →
**4.2B (11%)**. That is the standard sparsity ratio for this class and it is
what makes the decode bandwidth problem tractable.

> If you want a different total (say 30B or 50B), change `d_model` and
> `expert_ffn`; `n_layers` matters most for latency (serial dependency).

### W2 — the image model

FLUX.1 sizing: **19 double-stream + 38 single-stream** blocks, d_model=3072,
mlp_ratio=4, 1024² output → 64² latent / patch 2 → **1024 image tokens**, plus
512 text tokens. DiT core = **11.5B** params. Text encoders (T5-XXL + CLIP-L,
~4.9B) and VAE (~84M) are one-off per prompt and listed separately.

Per-image FLOPs at 28 steps → **787 TFLOP**. This is the single biggest compute
consumer and the reason the part needs >1 POPS-class dense throughput.

## 2. Why decode is bandwidth-bound and prefill is not

Arithmetic intensity `AI = FLOPs / bytes`:

- Decode: 1 token → each weight is touched once for 1 MAC-vector. `AI ≈ 2`
  FLOP/byte at INT8. The ridge point of any plausible machine is >100, so decode
  sits far left of the knee → **pure bandwidth**.
- Prefill: 4096 tokens → each weight is reused 4096 times. `AI ≈ 983` → right of
  the knee → **pure compute**.

This is the classic GEMV-vs-GEMM split and it does not go away at any precision.
It is the reason the microarchitecture has two data paths.

## 3. Bandwidth requirement

Decode streams the *active* weights once per token:

```
bytes/token = active_params × weight_bits / 8
            = 4.2e9 × 0.5  = 2.10 GB   @ FP4
```

At 50 tok/s with 70% DRAM efficiency: `2.10 GB × 50 / 0.7 = 150 GB/s`. Round to
**180 GB/s floor**. Note that at batch 1, weights dominate; batching amortises
them, which is why batch > 1 is listed as a v1 feature (it is nearly free
bandwidth-wise: batch 8 → same weight traffic, 8× the compute per byte).

## 4. Compute requirement

Two constraints, take the max:

- DiT: `787 TFLOP / 3 s / 0.30 efficiency = 874 TOPS`
- Prefill: `32 TFLOP / 0.5 s / 0.35 = 183 TOPS`

→ **DiT sets the number: ~874 TOPS minimum, design 1.4 POPS** for margin and
for a 2 s image target.

## 5. The SRAM trap

A naive reading of the KV cache says "put 3.2 GB of KV on-die" — impossible.
Size SRAM by *working set per block*, not by model total:

- largest block working set: `S · d_model · 2 (in/out) · fp16`
  = `1536 · 3072 · 2 · 2 = 18.9 MB`
- plus attention score tile and double buffering → **64 MB is comfortable,
  128 MB is generous**.

This is the correction that drops the design from an unbuildable 412 MB of SRAM
(this repo's first naive estimate) to something that can ship.

## 6. Precision ladder and where each is used

| Tensor | Recommended | Why |
|---|---|---|
| MoE expert weights | FP4 (MXFP4) | 19 GB → bandwidth win; MoE is tolerant of it |
| Attention / shared / router | FP8 E4M3 | sensitive to quantisation, keep quality |
| Activations | FP8 E4M3 | 2× over FP16 with minimal loss at these scales |
| KV cache | FP8 E4M3 (or INT8) | 0.81 GB @ 8k; quality-sensitive, don't go to FP4 |
| Norm / softmax / residual | FP16/BF16 | cheap, and errors here compound |
| DiT weights | FP8 E4M3 (FP4 is risky for image quality) | image models are less quant-tolerant |
| VAE | FP16 | tiny, quality-critical |

Open item D6: FP4 block scale convention (MX E8M0 vs NVFP4 FP8). Run the
accuracy study in `model/kernels.py` on real checkpoints before taping out.

## 7. What this budget does *not* model (be honest)

- **Expert routing skew.** At batch 1, top-8 of 128 means DRAM accesses are
  scattered and prefetch-unfriendly. Real decode bandwidth can be 1.5–2× the
  ideal. This is why the expert-prefetch engine is a first-class feature.
- **Memory controller overhead / refresh / page misses** — the 0.7 efficiency
  factor is optimistic for random expert access; use 0.5 for the risk case.
- **Thermal throttling** at 250 W in a small package.
- **Yield and cost** — see `docs/cost.md` (to write).
