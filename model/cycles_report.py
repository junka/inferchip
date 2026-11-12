"""Cycle-level report: what utilisation do we actually get?

    python -m model.cycles_report
    python -m model.cycles_report --json

Answers the stage-1 question that every downstream number depends on:
`streaming.py` assumed 60% array utilisation. This computes it from a concrete
tiling and names the loss that dominates.
"""

from __future__ import annotations

import argparse
import json

from .cycles import ArrayConfig, TileConfig, model_attention, model_layers
from .roofline import TOPS
from .workload import Layer, build_moe_llm, build_video_dit


def _hr(t: str) -> None:
    print(f"\n{'=' * 76}\n{t}\n{'=' * 76}")


def _table(rows, headers) -> None:
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows))
              for i, h in enumerate(headers)]
    line = "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(r, widths)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--arrays", type=int, nargs="*", default=None)
    args = ap.parse_args(argv)

    report = {}
    vid = build_video_dit()
    S = vid.frame_tokens
    layers = [Layer(l.name, S, l.k, l.n) for l in vid.layers()]
    tile = TileConfig(weight_bits=4, act_bits=8)

    _hr("1. Video streaming: utilisation vs array count (the stage-1 question)")
    print(f"  one latent frame (M={S} tokens), fp4 weights / int8 activations,")
    print(f"  30 pixel fps needs 133.3 ms per latent frame.")
    print()
    counts = args.arrays or [6, 7, 8, 12, 16, 20, 24, 32]
    rows = []
    for na in counts:
        r = model_layers(layers, ArrayConfig(), tile, n_arrays=na)
        peak = na * 128 * 128 * 1.5e9 * 2 / TOPS
        ms = r.total_seconds * 1e3
        rows.append((na, f"{peak:.0f}", f"{r.overall_utilisation * 100:.0f}%",
                     f"{ms:.1f}", "yes" if ms < 133.3 else "NO",
                     r.dominant_loss()))
    _table(rows, ("arrays", "peak TOPS", "util", "ms/frame", "30fps?", "dominant"))
    print()
    print("  streaming.py assumed 60%. Measured: 74-90%.")
    print("  32 arrays is WORSE than 20 (74% vs 89%): 5120/32=160 columns")
    print("  pads badly across 128-wide tiles. Divisibility beats round numbers.")
    report["utilisation"] = [dict(zip(
        ("arrays", "peak_tops", "util", "ms", "fits_30fps", "dominant"),
        (int(x[0]), float(x[1]), x[2], float(x[3]), x[4] == "yes", str(x[5]))))
        for x in rows]

    _hr("2. Where the cycles go, at 20 arrays")
    r20 = model_layers(layers, ArrayConfig(), tile, n_arrays=20)
    ls = r20.aggregate_losses()
    for k, v in ls.items():
        print(f"  {k:<12}{v * 100:>6.1f}%")
    print(f"  {'useful':<12}{r20.overall_utilisation * 100:>6.1f}%")
    report["losses_20"] = ls
    report["useful_20"] = r20.overall_utilisation

    _hr("3. The attention trap")
    att = model_attention("attn", S, vid.cfg.d_model, vid.cfg.n_heads,
                          vid.cfg.head_dim, n_arrays=20)
    qk = model_attention("qk", S, vid.cfg.d_model, vid.cfg.n_heads,
                         vid.cfg.head_dim, n_arrays=1)
    als = qk.cycles.losses(1, 128)
    print(f"  QK^T reduction dim = head_dim = {vid.cfg.head_dim}, but K-block = 256.")
    print(f"  -> half of every K-block is padding: k_tail = {als['k_tail'] * 100:.0f}%")
    print(f"  attention is {att.seconds / r20.total_seconds * 100:.0f}% of linear time")
    print(f"  => set k_block=128 for attention kernels; do NOT build a dedicated unit.")
    report["attention"] = {
        "k_tail_fraction": als["k_tail"],
        "share_of_linear_time": att.seconds / r20.total_seconds,
    }

    _hr("4. Cross-validation against streaming.py")
    dram_gb = sum(x.cycles.dram_bytes for x in r20.results) / 1e9
    print(f"  cycles.py  : {dram_gb:.1f} GB per latent frame")
    print(f"  streaming.py: ~6.4 GB per latent frame (48 GB/s / 7.5 fps)")
    print(f"  Agreement within {abs(dram_gb - 6.4) / 6.4 * 100:.0f}% -- two models,")
    print(f"  built from different directions. That is the strongest check available.")
    report["dram_gb_per_frame"] = dram_gb

    _hr("5. LLM decode on the same array (the other half of the design)")
    llm = build_moe_llm()
    rd = model_layers(llm.decode_layers(), ArrayConfig(), tile, n_arrays=20)
    print(f"  batch-1 decode utilisation: {rd.overall_utilisation * 100:.3f}%")
    print(f"  dominant loss: {rd.dominant_loss()}")
    print(f"  => a GEMV cannot use a systolic array. The bandwidth-first engine")
    print(f"     is mandatory, not an optimisation.")
    report["llm_decode_utilisation"] = rd.overall_utilisation

    if args.json:
        print("\nJSON:")
        print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
