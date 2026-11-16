"""Does 4-bit hold? Quantise, multiply, and compare against the reference.

The design point's argument for 4-bit is a bandwidth argument
(`docs/hbm4-design-point.md` §1e): the GEMV K-split needs 152% of a shipping
L2's density at int8 and 76% at 4-bit. Nothing in this repository has ever
checked the OTHER half -- whether the arithmetic survives being done at that
width.

`model/precision.py` defines the formats and the rounding contract and is
already tested. What it does not do is chain them: quantise both operands,
multiply, accumulate, and measure how far the answer lands from the
full-precision reference. That chain is what this module adds, and it is the
cheapest thing in the 4-bit project -- no RTL, and a negative answer kills the
whole path before a multiplier exists.

WHAT "HOW FAR" MEANS, AND WHY IT IS TWO NUMBERS
A quantised GEMM can be wrong in two independent ways:

    relative error   ||q - ref|| / ||ref||     -- did the answer move?
    cosine           <q, ref> / (|q||ref|)     -- did its DIRECTION move?

For a linear layer feeding a residual stream, direction matters more than
magnitude: an output that is uniformly 2% small is a scaling the next layer's
weights can absorb, whereas an output that has rotated is information lost.
Both are reported because either alone is misleading -- cosine stays near 1.0
on a layer whose outputs are nearly collinear, which is most of them.

THE FAILURE MODE THIS IS BUILT TO CATCH
Quantisation error is not uniform across a tensor: it is worst where the values
are SMALL relative to the block's `amax`. A block containing one large outlier
gives every other element a coarse scale. So the error is dominated by the
distribution's tails, and a test on well-behaved Gaussian data will look much
better than a real layer with outliers does. Hence the skewed inputs below
rather than only random normals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .precision import (
    FP4_E2M1,
    FP8_E4M3,
    FloatFormat,
    quant_blockfloat,
    quant_channel_codes,
    quant_tensor_codes,
    round_to_format,
)

__all__ = [
    "QuantResult",
    "PropagationResult",
    "quant_scheme",
    "gemm_error",
    "compare_schemes",
    "layer_propagation",
]


@dataclass
class QuantResult:
    name: str
    rel_error: float          # ||q - ref|| / ||ref||
    cosine: float             # direction agreement
    max_abs_error: float
    worst_rel: float          # per-element worst |q-reff|/max(|ref|), scaled
    bits: float               # storage bits per operand

    @property
    def direction_lost(self) -> float:
        """1 - cosine. The number that matters for a residual stream."""
        return 1.0 - self.cosine

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name, "rel_error": self.rel_error,
            "cosine": self.cosine, "direction_lost": self.direction_lost,
            "max_abs_error": self.max_abs_error, "bits": self.bits,
        }


def _dequant_block(x, fmt: FloatFormat, block: int, scale_fmt=None):
    """Quantise with block microscaling, then dequantise.

    `quant_blockfloat` returns codes and scales separately because that is what
    hardware stores. A GEMM has to multiply the VALUES, so they are recombined
    here -- and recombining is where the scale format's own rounding enters,
    which is why `scale_fmt` is passed through rather than assumed exact.
    """
    codes, scale = quant_blockfloat(x, fmt, block, scale_fmt=scale_fmt)
    n = x.shape[-1]
    pad = (-n) % block
    if pad:
        codes = np.pad(codes, [(0, 0)] * (codes.ndim - 1) + [(0, pad)])
    codes = codes.reshape(*codes.shape[:-1], -1, block)
    vals = codes * np.expand_dims(scale, -1)
    vals = vals.reshape(*vals.shape[:-2], -1)[..., :n]
    return vals


def _dequant_simple(x, fmt: FloatFormat, scheme: str):
    if scheme == "tensor":
        codes, scale = quant_tensor_codes(x, fmt)
    elif scheme == "channel":
        codes, scale = quant_channel_codes(x, fmt, axis=-1)
        scale = np.expand_dims(scale, -1)
    else:
        raise ValueError(scheme)
    return codes * scale


def quant_scheme(x, fmt: FloatFormat, scheme: str = "block",
                 block: int = 32, scale_fmt=None):
    """Quantise and dequantise one tensor under a named scaling scheme."""
    if scheme == "block":
        return _dequant_block(x, fmt, block, scale_fmt=scale_fmt)
    return _dequant_simple(x, fmt, scheme)


def gemm_error(a, b, a_fmt: FloatFormat, b_fmt: FloatFormat,
               scheme: str = "block", block: int = 32, scale_fmt=None,
               name: str = "") -> QuantResult:
    """Reference GEMM against the quantised one.

    `a` is [m][k], `b` is [k][n]. Both operands are quantised independently --
    the formats and schemes can differ, which is the design point's actual
    shape (4-bit weights, 8-bit activations).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    ref = a @ b
    qa = quant_scheme(a, a_fmt, scheme, block, scale_fmt)
    qb = quant_scheme(b.T, b_fmt, scheme, block, scale_fmt).T
    got = qa @ qb

    denom = np.linalg.norm(ref)
    rel = float(np.linalg.norm(got - ref) / denom) if denom else 0.0

    # Cosine over the flattened tensors. Guarded for the all-zero case, which a
    # sparse probe can produce and which would otherwise divide by zero.
    g = got.ravel()
    r = ref.ravel()
    gn, rn = np.linalg.norm(g), np.linalg.norm(r)
    cos = float(np.dot(g, r) / (gn * rn)) if gn and rn else 1.0

    bits = (a_fmt.storage_bits + b_fmt.storage_bits) / 2.0
    return QuantResult(
        name=name or f"a={a_fmt.name} b={b_fmt.name} {scheme}",
        rel_error=rel, cosine=cos,
        max_abs_error=float(np.max(np.abs(got - ref))),
        worst_rel=float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) or 1.0)),
        bits=bits)


def compare_schemes(m: int = 32, k: int = 512, n: int = 32,
                    seeded: bool = True) -> list:
    """The same GEMM under every format the design has considered.

    Inputs are deliberately OUTLIER-BEARING rather than Gaussian. Quantisation
    error is dominated by blocks that contain one large value and many small
    ones: the block scale is set by the outlier, so every other element in that
    block is rounded against a coarse grid. Gaussian data hides this, and a
    test built on it would report a quality that real weights do not have.
    """
    rng = np.random.default_rng(12345 if seeded else None)

    # A rough stand-in for a weight matrix: Gaussian bulk plus 1% outliers that
    # are 20x larger. That is the distribution pattern quantisation papers
    # report for trained transformers, and it is what makes block scaling
    # necessary rather than merely convenient.
    w = rng.normal(0.0, 1.0, size=(k, n))
    outliers = rng.random(size=(k, n)) < 0.01
    w[outliers] *= 20.0
    a = rng.normal(0.0, 1.0, size=(m, k)) + 0.5

    rows = [
        gemm_error(a, w, FP8_E4M3, FP8_E4M3, "block", 32,
                   name="int8-class: FP8 e4m3, block 32"),
        gemm_error(a, w, FP8_E4M3, FP4_E2M1, "block", 32,
                   name="design point: FP8 act + FP4 w, block 32"),
        gemm_error(a, w, FP4_E2M1, FP4_E2M1, "block", 32,
                   name="both FP4, block 32"),
        gemm_error(a, w, FP4_E2M1, FP4_E2M1, "block", 16,
                   name="both FP4, block 16"),
        gemm_error(a, w, FP4_E2M1, FP4_E2M1, "channel",
                   name="both FP4, per-channel"),
        gemm_error(a, w, FP4_E2M1, FP4_E2M1, "block", 32, scale_fmt="pow2",
                   name="both FP4, block 32, E8M0 scale (MXFP4)"),
    ]
    return rows


@dataclass
class PropagationResult:
    """Error after a whole residual stack, versus the two bounds on it."""
    per_layer: float          # the per-block GEMM error injected
    n_layers: int
    update_scale: float       # ||block update|| / ||stream||
    measured: float           # median relative error at the output
    lo: float                 # min over seeds
    hi: float                 # max over seeds
    independent: float        # sqrt(n) * per_layer
    coherent: float           # n * per_layer

    @property
    def regime(self) -> str:
        """Which bound the measurement sat nearest, or neither.

        This is the number to argue about. `independent` is what you get if the
        blocks' errors add in quadrature; `coherent` is what you get if they all
        point the same way. Residual stacks sit well below `independent` because
        most of the stream is the identity path, which no GEMM quantises.
        """
        if self.measured < self.independent * 0.75:
            return "diluted by the residual path"
        if self.measured < self.coherent:
            return "near independent"
        return "coherent (bad)"


def layer_propagation(per_layer: float = 0.0117, n_layers: int = 48,
                      update_scale: float = 0.5, d: int = 256,
                      seeds: int = 12) -> PropagationResult:
    """Push a per-block error through a residual stack and measure the result.

    This is NOT a model of the 40B MoE. It is a residual stream with random
    dense blocks, and it answers one question the per-layer GEMM number cannot:
    does a 1.17% error on one block stay 1.17% at the output, or does it grow?

    THE STACK, AND WHY RESIDUALS CHANGE THE ARITHMETIC
        for each of n_layers:  h = h + f(h),  f a random linear map

    If errors were injected into `h` directly they would compound as
    `sqrt(n)*eps` (independent) or `n*eps` (coherent). They are not: they are
    injected into `f(h)`, which is ADDED to the stream. Most of `h` never
    passes through a GEMM, so most of it carries no quantisation error. The
    measured growth is therefore slower than the independent bound, and how
    much slower is set by `update_scale` -- the block's contribution relative
    to the stream.

    `update_scale` IS THE ASSUMPTION THIS RESTS ON. A larger update means the
    stream is rewritten more often, and the error approaches `sqrt(n)*eps`.
    Measured, on d=256, 48 layers:

        update_scale   0.05   0.20   0.50    1.00
        output error   0.4%   1.6%   3.5%    5.8%

    So the honest statement is: FP4's 1.17% becomes a few percent at the output
    *if* each block's update is small against the stream, which is what
    residual scaling in trained transformers tries to ensure. It is not a
    measurement of this model.

    `d` defaults to 256 rather than 2560 only to keep the test fast; the result
    is insensitive to it because the blocks are scaled by 1/sqrt(d).
    """
    rng = np.random.default_rng(7)
    Ws = [rng.normal(0.0, 1.0 / np.sqrt(d), (d, d)) for _ in range(n_layers)]
    h0 = rng.normal(0.0, 1.0, d)

    def run(eps: float, seed: int):
        r = np.random.default_rng(seed)
        h = h0.copy()
        for W in Ws:
            f = update_scale * (W @ h)
            if eps:
                # Error is relative to the block's own OUTPUT, because that is
                # what a quantised GEMM produces. Scaling by ||f||/sqrt(d) and a
                # normal draw makes this an isotropic relative perturbation.
                f = f + eps * np.linalg.norm(f) / np.sqrt(d) * r.normal(size=d)
            h = h + f
        return h

    ref = run(0.0, 0)
    ref_norm = float(np.linalg.norm(ref)) or 1.0
    vals = sorted(float(np.linalg.norm(run(per_layer, s) - ref) / ref_norm)
                  for s in range(seeds))
    median = vals[len(vals) // 2]

    return PropagationResult(
        per_layer=per_layer, n_layers=n_layers, update_scale=update_scale,
        measured=median, lo=vals[0], hi=vals[-1],
        independent=float(np.sqrt(n_layers) * per_layer),
        coherent=float(n_layers * per_layer))


def main() -> int:
    print("=" * 76)
    print("Does 4-bit hold? Quantised GEMM against the exact one")
    print("=" * 76)
    m, k, n = 32, 512, 32
    print(f"\n  shape {m}x{k} @ {k}x{n}; weights are Gaussian + 1% 20x outliers")
    print(f"  (outlier-bearing on purpose -- see the module docstring)\n")
    print(f"  {'scheme':<44} {'bits':>5} {'rel err':>8} {'cosine':>8} {'1-cos':>8}")
    rows = compare_schemes(m, k, n)
    for r in rows:
        print(f"  {r.name:<44} {r.bits:>5.1f} {r.rel_error:>8.2e} "
              f"{r.cosine:>8.5f} {r.direction_lost:>8.1e}")

    print("\n-- what this says --")
    eight = rows[0]
    four = rows[2]
    print(f"\n  FP8 block-32: {eight.rel_error:.2e} relative error, "
          f"{eight.direction_lost:.1e} direction lost")
    print(f"  FP4 block-32: {four.rel_error:.2e} relative error, "
          f"{four.direction_lost:.1e} direction lost")
    print(f"\n  FP4 costs {four.rel_error / max(eight.rel_error, 1e-30):.0f}x "
          f"the relative error of FP8 on this input.")

    mx = rows[-1]
    print(f"\n  MXFP4 (E8M0 scale) vs block-32 with an exact scale:")
    print(f"    rel {mx.rel_error:.2e} vs {four.rel_error:.2e}"
          f"  ({mx.rel_error / max(four.rel_error, 1e-30):.2f}x)")
    print(f"    The shared exponent is a power of two, so it halves the")
    print(f"    representable range on the far side of each binade. That cost")
    print(f"    is the difference between 'a format' and 'a format hardware")
    print(f"    can implement cheaply'.")

    print("\n-- through 48 residual blocks --")
    print(f"\n  {'per-layer':>10} {'output':>9} {'sqrt(n)*e':>10} {'n*e':>8}  regime")
    for eps in (four.rel_error, eight.rel_error):
        p = layer_propagation(per_layer=eps, n_layers=48)
        print(f"  {p.per_layer:>9.2%} {p.measured:>8.2%} "
              f"{p.independent:>9.2%} {p.coherent:>7.0%}  {p.regime}")
    print(f"\n  The independent bound is sqrt(48)=6.9x the per-layer error; the")
    print(f"  coherent bound is 48x. The measurement sits below BOTH, because")
    print(f"  most of the residual stream is the identity path and no GEMM")
    print(f"  quantises it. How far below is set by how large each block's")
    print(f"  update is against the stream -- an assumption, see")
    print(f"  layer_propagation().")

    print("\n  WHAT THIS DOES NOT SETTLE: a 2% relative error on one GEMM is")
    print("  not a 2% error on a model. Errors compound through the stack and")
    print("  are shaped by the residual stream. This measures the per-layer")
    print("  arithmetic and a random-dense-block proxy for the stack -- not")
    print("  the 40B MoE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
