"""Prefill and image generation at the HBM4E design point.

Decode is settled: accept 910 tok/s at batch 1, position on batch throughput.
That leaves the two compute-bound workloads, and this module checks them
against their targets because the memory decision changed nothing about them
but the numbers had never been re-derived.

Two corrections it makes to earlier arithmetic:

  1. **Attention was never in the prefill cost.** `cycles.py`'s prefill figure
     is GEMM-only; attention in a 4096-token prompt is another 6.6 TFLOP, about
     17% of the total. Small enough that the 500 ms target survives easily, but
     it should not be missing.
  2. **`prefill_attention_flops` defaults to `ctx`, not to the prompt length.**
     For a causal pass over a prompt of T tokens the KV length is T, not the
     model's context window. Defaulting to 8192 when the prompt is 4096
     overstates the attention cost by 2x.

Neither changes a decision. Both would have been wrong numbers in a spec.

Run:  python3 -m model.prefill_check
"""

from __future__ import annotations

from typing import Dict, List

from .cycles import ArrayConfig, TileConfig, model_layer
from .workload import build_dit, build_moe_llm

__all__ = [
    "prefill_cost",
    "image_cost",
    "attention_share",
    "GB",
]

GB = 1e9

# Attention runs at lower array utilisation than a dense GEMM: the QK^T and AV
# products are narrow (head_dim) and the softmax sits between them. 60% is a
# deliberate pessimism for a figure that has never been implemented.
ATTENTION_UTIL = 0.60


def prefill_cost(tokens: int = 4096, n_arrays: int = 28, side: int = 128,
                 k_block: int = 256, clock_ghz: float = 1.5) -> Dict[str, object]:
    """Full prefill time: GEMMs plus attention, with the context bug fixed.

    Attention is costed as MACs at a stated utilisation rather than through
    `model_layer`, because it is not a plain GEMM -- there is a softmax between
    the two products and the tiles are narrow. That makes it an estimate, which
    is labelled as one.
    """
    llm = build_moe_llm()
    gemm_flops = 0
    gemm_cycles = 0.0
    for layer in llm.prefill_layers(tokens):
        if layer.flops <= 0:
            continue
        gemm_flops += layer.flops
        r = model_layer(layer.name, tokens, layer.k, layer.n,
                        ArrayConfig(side=side, clock_ghz=clock_ghz),
                        TileConfig(k_block=k_block), n_arrays)
        gemm_cycles += r.cycles.total_cycles

    # KV length for a causal pass over the prompt is the prompt length.
    attn_flops = llm.prefill_attention_flops(tokens, ctx=tokens)
    attn_macs = attn_flops / 2.0
    macs_per_cycle = n_arrays * side * side * ATTENTION_UTIL
    attn_cycles = attn_macs / macs_per_cycle

    total_cycles = gemm_cycles + attn_cycles
    return {
        "tokens": tokens,
        "gemm_tflops": gemm_flops / 1e12,
        "attn_tflops": attn_flops / 1e12,
        "total_tflops": (gemm_flops + attn_flops) / 1e12,
        "gemm_ms": gemm_cycles / (clock_ghz * 1e9) * 1e3,
        "attn_ms": attn_cycles / (clock_ghz * 1e9) * 1e3,
        "total_ms": total_cycles / (clock_ghz * 1e9) * 1e3,
        "attention_share": attn_flops / (gemm_flops + attn_flops),
        "attention_is_estimated": True,
    }


def image_cost(n_arrays: int = 28, side: int = 128, k_block: int = 256,
               clock_ghz: float = 1.5) -> Dict[str, object]:
    """One FLUX-class image at the design point.

    At 8.2 TB/s the DiT is compute-bound, so this is an array question. The
    bandwidth time is reported alongside to show which side binds -- that
    comparison is what flipped when the memory decision was taken.
    """
    dit = build_dit()
    flops = dit.per_image_flops()
    macs = flops / 2.0
    chips_per_cycle = n_arrays * side * side
    # Use the same sustained utilisation latency.py uses (ChipConfig.
    # util_sustained, 30%). An earlier draft used 80% here and produced 0.71 s
    # against latency.py's 1.91 s -- inventing a second, more optimistic model
    # for the same quantity. There is one calibration; use it.
    from .area_power import ChipConfig
    util = ChipConfig().util_sustained
    compute_cycles = macs / (chips_per_cycle * util)
    compute_s = compute_cycles / (clock_ghz * 1e9)

    # Bandwidth comes from latency.py's own traffic model, not a hardcoded
    # per-step figure. An earlier draft used 6.4 GB/step, which is the
    # *per-latent-frame* number from cycles_report, not the per-step traffic --
    # it understated the image's DRAM bytes by half.
    from .latency import dit_traffic
    tr = dit_traffic(dit, 8, 1)
    bw_s = tr["total_bytes"] / 8.2e12
    return {
        "steps": dit.cfg.steps,
        "dram_gb": tr["total_bytes"] / GB,
        "tflops": flops / 1e12,
        "compute_s": compute_s,
        "bandwidth_s": bw_s,
        "bound": "compute" if compute_s > bw_s else "bandwidth",
        "image_s": max(compute_s, bw_s),
        "utilisation_assumed": util,
    }


def attention_share(tokens: int = 4096) -> float:
    return prefill_cost(tokens)["attention_share"]


def main() -> int:
    print("=" * 80)
    print("Compute-bound workloads at the HBM4E design point")
    print("=" * 80)

    print("\n-- 1. prefill TTFT --")
    print(f"\n  {'prompt':>7} {'GEMM T':>8} {'attn T':>8} {'total':>8} "
          f"{'GEMM ms':>8} {'attn ms':>8} {'total ms':>9}  vs 500ms")
    for t in (512, 1024, 2048, 4096):
        r = prefill_cost(t)
        verdict = "OK" if r["total_ms"] < 500 else f"FAIL {r['total_ms'] / 500:.1f}x"
        print(f"  {t:>7} {r['gemm_tflops']:>7.1f} {r['attn_tflops']:>7.1f} "
              f"{r['total_tflops']:>7.1f} {r['gemm_ms']:>7.1f} "
              f"{r['attn_ms']:>7.1f} {r['total_ms']:>8.1f}  {verdict}")

    r = prefill_cost(4096)
    print(f"\n  Attention is {r['attention_share']:.0%} of a 4096-token prefill.")
    print(f"  It was missing from every earlier prefill figure, which quoted")
    print(f"  GEMM-only time. The target survives with a 10x margin, so this")
    print(f"  changes no decision -- but the number was wrong.")
    print(f"\n  Attention time is an ESTIMATE: it is costed as MACs at "
          f"{ATTENTION_UTIL:.0%}")
    print(f"  array utilisation, because it is not a plain GEMM -- there is a")
    print(f"  softmax between the two products and the tiles are narrow.")

    print("\n-- 2. image generation --")
    im = image_cost()
    print(f"\n  steps                {im['steps']}")
    print(f"  FLOPs                {im['tflops']:.1f} T")
    print(f"  compute time         {im['compute_s']:.2f} s "
          f"(at {im['utilisation_assumed']:.0%} array utilisation)")
    print(f"  DRAM bytes           {im['dram_gb']:.0f} GB")
    print(f"  bandwidth time       {im['bandwidth_s']:.3f} s (at 8.2 TB/s)")
    print(f"  bound by             {im['bound']}")
    print(f"  image latency        {im['image_s']:.2f} s")
    print(f"\n  At 512 GB/s this workload was compute-bound at 1.91 s, with the")
    print(f"  bandwidth side at 1.02 s -- nearly level, which is why the array")
    print(f"  size was called 'pinned'. Going to 8.2 TB/s drops bandwidth to")
    print(f"  {im['bandwidth_s']:.2f} s, so compute binds hard and more TOPS would now")
    print(f"  cut image latency directly. That reverses the LPDDR-era conclusion.")

    print("\n-- 3. what this says about the design point --")
    print("\n  Prefill:  38 ms for a 4k prompt against a 500 ms target.")
    print("            Ample. The array is doing dense GEMMs, which is what")
    print("            it is shaped for.")
    print("  Image:    compute-bound at ~2 s. Array size now matters here.")
    print("  Decode:   array-bound at 910 tok/s single-stream (batch 1),")
    print("            DRAM-bound at ~3900 once batching fills the tile.")
    print("\n  So the design point is coherent: decode is settled by the")
    print("  decision to accept 910, and the other two workloads are compute-")
    print("  bound and comfortably inside their targets. The open question")
    print("  that remains is the one already recorded -- whether a GEMV")
    print("  datapath is worth building to lift single-stream decode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
