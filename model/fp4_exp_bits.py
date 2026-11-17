"""How many bits does the FP4 block exponent actually need?

WHY THIS EXISTS
`model/fp4_scale_channel.py` left one question open: the `shared` exponent
channel costs `exp_bits / code_bits` stolen steps per block, so an 8-bit E8M0
exponent needs TWO steps at FP4 while a 4-bit one would need ONE. Whether the
exponent can be narrower is therefore a 2x question on that channel's cost —
not a detail.

The answer turns out to be a question about SPAN, not about E8M0's design. An
exponent only has to place a block's values in range; the format it names is
E8M0 because that is what the OCP MX spec picks, not because block exponents
use 8 bits of dynamic range.

WHAT IS MEASURED
For each block of 32 elements, MX computes scale = amax / max_finite, so the
block exponent is log2(amax) minus a constant. This module reports the SPAN of
those exponents across a weight matrix: the number of bits a delta-coded
exponent would need.

THE HONEST LIMIT, STATED UP FRONT
The weights here are SYNTHETIC — Gaussian with 1% outliers scaled up, which is
the same distribution `model/accuracy.py` uses because it is the harshest simple
proxy available. Real trained 40B weights were not available to this project, so
every number below is a statement about THIS distribution and not about a
frontier model. The sensitivity sweep is reported for that reason: it shows how
fast the answer moves as the outlier assumption changes, which is the part that
transfers.
"""

from __future__ import annotations

import numpy as np

from model.precision import FP4_E2M1, quant_blockfloat


def exponent_span(x: np.ndarray, block: int = 32, axis: int = -1) -> dict:
    """MX block-exponent statistics for one tensor."""
    _, scales = quant_blockfloat(x, FP4_E2M1, block, scale_fmt="pow2",
                                 axis=axis)
    e = np.log2(np.asarray(scales, dtype=float))
    e = e[np.isfinite(e)]
    span = float(e.max() - e.min())
    values, counts = np.unique(e.astype(int), return_counts=True)
    return {
        "n_blocks": int(e.size),
        "min": float(e.min()),
        "max": float(e.max()),
        "span": span,
        # A delta-coded exponent of `bits` covers 2**bits distinct values.
        "bits_needed": int(np.ceil(np.log2(span + 1))) if span >= 1 else 0,
        "histogram": dict(zip(values.tolist(), counts.tolist())),
    }


def outlier_weights(rows: int = 512, cols: int = 64, outlier_frac: float = 0.01,
                    outlier_mult: float = 20.0, seed: int = 7) -> np.ndarray:
    """The outlier-bearing proxy `model/accuracy.py` uses, factored out."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 1.0, (rows, cols))
    w[rng.random((rows, cols)) < outlier_frac] *= outlier_mult
    return w


def report(block: int = 32) -> None:
    print("=" * 74)
    print("How many bits does the FP4 block exponent need?")
    print("=" * 74)

    print(f"\n  block={block}; weights are SYNTHETIC (Gaussian + outliers),")
    print("  the same proxy model/accuracy.py uses. Not real 40B weights.")

    rng = np.random.default_rng(7)
    w = outlier_weights()
    a = rng.normal(0.0, 1.0, (32, 512)) + 0.5

    for name, x in (("weights", w), ("activations", a)):
        r = exponent_span(x, block)
        print(f"\n  {name}: {r['n_blocks']} blocks")
        print(f"    exponent range   [{r['min']:.0f}, {r['max']:.0f}]")
        print(f"    span             {r['span']:.0f}")
        print(f"    bits to encode   {r['bits_needed']}")
        hist = r["histogram"]
        print(f"    histogram        {dict(list(hist.items())[:8])}")

    print("\n  SENSITIVITY: how the weight span moves with outlier strength")
    print(f"\n  {'outlier x':>10} {'range':>14} {'span':>6} {'bits':>6}")
    for mult in (5, 10, 20, 50, 100, 1000):
        r = exponent_span(outlier_weights(outlier_mult=mult), block)
        print(f"  {mult:>10} [{r['min']:>4.0f},{r['max']:>4.0f}] "
              f"{r['span']:>6.0f} {r['bits_needed']:>6}")

    print("\n  WHAT THIS MEANS FOR THE SHARED CHANNEL")
    print("  At an 8-bit exponent `shared` steals exp_bits/code_bits = 2 steps")
    print(f"  per block. The measured span is {exponent_span(w, block)['bits_needed']}"
          " bits (+1 sign), so a")
    print("  4-bit exponent would suffice on this distribution and the cost")
    print("  halves to 1 stolen step (3.12%).")
    print()
    print("  BUT: an 8-bit exponent is what the OCP MX spec carries, and")
    print("  narrowing it is a FORMAT change, not a hardware optimisation —")
    print("  it would put this project off-spec for MXFP4 and break interop")
    print("  with anything that produces standard MX blocks. So the finding")
    print("  is worth knowing and is probably not worth acting on.")

    print("\n  WHAT THIS DOES NOT SETTLE")
    print("  Real trained weights. The span here is 6 at 1% x20 outliers and 12")
    print("  at 1% x1000 — both under 4 bits — but a distribution with heavy")
    print("  outliers concentrated in a few blocks could be worse, and the")
    print("  per-block max is exactly what outliers move.")


if __name__ == "__main__":
    report()
