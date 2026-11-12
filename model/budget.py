"""Entry point: print the numbers the spec is built on.

    python -m model.budget            # full report
    python -m model.budget --json     # machine-readable
"""

from __future__ import annotations

import argparse
import json

from .precision import FP4_E2M1, FP8_E4M3, FP8_E5M2, FP16, bits_of
from .roofline import GB, TOPS, model_memory, phase_analysis, recommend, roofline
from .workload import build_dit, build_moe_llm


def _hr(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def _fmt_params(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    return f"{n:.0f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--target-decode-tps", type=float, default=40.0)
    ap.add_argument("--target-image-s", type=float, default=3.0)
    args = ap.parse_args(argv)

    llm = build_moe_llm()
    dit = build_dit()
    c = llm.cfg

    report = {}

    _hr("1. Model: 40B-class sparse MoE LLM (decode + prefill)")
    total, active = llm.total_params(), llm.active_params()
    print(f"params total        : {_fmt_params(total)}")
    print(f"params active/token : {_fmt_params(active)}  ({active / total * 100:.1f}% of total)")
    print(f"layers / d_model    : {c.n_layers} / {c.d_model}")
    print(f"experts / top-k     : {c.n_experts} / {c.top_k}  (+{c.shared_experts} shared)")
    print(f"attention           : {c.n_heads} heads, {c.n_kv_heads} KV heads (GQA)")
    print(f"context / batch     : {llm.ctx} tok / {llm.batch}")

    report["llm"] = {
        "params_total": total,
        "params_active": active,
        "active_ratio": active / total,
        "layers": c.n_layers,
        "d_model": c.d_model,
        "experts": c.n_experts,
        "top_k": c.top_k,
    }

    _hr("2. Weight memory vs precision (does it fit on one package?)")
    print(f"{'format':<10}{'bits/param':>11}{'weights GB':>13}{'KV ctx=8k GB':>15}{'total GB':>11}")
    for fmt in (FP16, FP8_E4M3, FP8_E5M2, FP4_E2M1, "int8", "int4"):
        wb = bits_of(fmt) if not isinstance(fmt, str) else (8 if fmt == "int8" else 4)
        kvb = 16 if fmt is FP16 else 8
        m = model_memory(llm, weight_bits=wb, kv_bits=kvb)
        print(f"{str(fmt):<10}{wb:>11}{m.weights / GB:>13.1f}{m.kv_cache / GB:>15.2f}{m.total / GB:>11.1f}")
        report.setdefault("memory", {})[str(fmt)] = m.as_gb()

    _hr("3. Memory floor: what has to be on-die vs DRAM")
    print(f"expert weights      : {llm.expert_params() * 0.5 / GB:>8.2f} GB @ int4")
    print(f"attention weights   : {llm.attention_params() * 0.5 / GB:>8.2f} GB @ int4")
    print(f"KV cache @ ctx 8k   : {llm.kv_bytes(bits=8) / GB:>8.2f} GB @ int8, batch 1")
    print(f"KV cache @ ctx 32k  : {llm.kv_bytes(bits=8, ctx=32768) / GB:>8.2f} GB @ int8, batch 1")
    print("=> weights cannot fit in SRAM. The design is a DRAM-streaming engine.")

    _hr("4. Roofline: decode (GEMV) vs prefill (GEMM) @ int8")
    pa = phase_analysis(llm, weight_bits=8, act_bits=16, peak_tops=1000, peak_bw_gbs=1600)
    for phase in ("decode", "prefill"):
        r = pa[phase]
        print(f"{phase:<9} FLOPs {r['flops'] / 1e12:>9.2f} T   "
              f"bytes {r['bytes'] / GB:>8.2f} GB   "
              f"AI {r['arithmetic_intensity']:>7.1f} F/B   "
              f"{r['bound']:<10} util {r['utilization'] * 100:>5.1f}%")
    report["roofline_int8"] = pa

    _hr("5. Required hardware to hit targets")
    rec = recommend(llm, dit, weight_bits=4,
                    target_decode_tps=args.target_decode_tps,
                    target_image_s=args.target_image_s)
    print(f"decode target       : {args.target_decode_tps:.0f} tok/s  "
          f"-> need BW {rec['required_bandwidth_gbs']:.0f} GB/s")
    print(f"compute target      : {rec['required_tops']:.1f} TOPS dense "
          f"(for {args.target_image_s:.1f}s/image DiT + prefill)")
    print(f"SRAM floor          : {rec['working_set_floor_mb']:.0f} MB "
          f"(one pipeline tile; below this the array starves)")
    print(f"SRAM recommended    : {rec['recommended_sram_mb']:.0f} MB "
          f"(buffering + expert scatter + KV slice)")
    print(f"proposed design     : {rec['design_point'].name}  "
          f"{rec['design_point'].peak_tops:.0f} TOPS / "
          f"{rec['design_point'].peak_bw_gbs:.0f} GB/s / "
          f"{rec['design_point'].sram_mb:.0f} MB SRAM / {rec['design_point'].process}")
    print(f"predicted           : decode {rec['design_decode_tps']:.1f} tok/s, "
          f"prefill(4k) {rec['design_prefill_s']:.2f}s, "
          f"image {rec['design_image_s']:.2f}s")
    report["recommendation"] = {
        "required_bandwidth_gbs": rec["required_bandwidth_gbs"],
        "required_tops": rec["required_tops"],
        "working_set_floor_mb": rec["working_set_floor_mb"],
        "recommended_sram_mb": rec["recommended_sram_mb"],
        "design": {
            "name": rec["design_point"].name,
            "peak_tops": rec["design_point"].peak_tops,
            "peak_bw_gbs": rec["design_point"].peak_bw_gbs,
            "sram_mb": rec["design_point"].sram_mb,
            "process": rec["design_point"].process,
        },
        "predicted_decode_tps": rec["design_decode_tps"],
        "predicted_prefill_s": rec["design_prefill_s"],
        "predicted_image_s": rec["design_image_s"],
        "kv_cache_gb": rec["kv_cache_gb"],
    }

    _hr("6. DiT (image generation) workload")
    dc = dit.cfg
    print(f"tokens (image+text) : {dit.image_tokens} + {dc.text_tokens} = {dit.joint_tokens}")
    print(f"blocks              : {dc.depth_double} double + {dc.depth_single} single")
    print(f"params              : {_fmt_params(dit.params())}")
    print(f"FLOPs/image ({dc.steps} steps): {dit.per_image_flops() / 1e12:.2f} T")
    report["dit"] = {
        "params": dit.params(),
        "flops_per_image": dit.per_image_flops(),
        "tokens": dit.joint_tokens,
        "steps": dc.steps,
    }

    if args.json:
        print("\nJSON:")
        print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
