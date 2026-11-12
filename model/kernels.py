"""Bit-faithful GEMM golden model.

This is the *golden reference* the RTL must match, so it models the datapath
numerics honestly rather than just doing a float matmul.

Operand convention (matches real weight storage, row-major, K innermost):

    activations  A  : (M, K)   quantised per row / per block along K
    weights      W  : (N, K)   quantised per row / per block along K
    output       Y  : (M, N)   = A @ W.T

Keeping W as (N, K) means the block scale tensor is (N, K/block) with no
transposes anywhere, which is what the hardware sees.

  INT8   : int8 x int8 -> exact int32 accumulator (no rounding, ever)
  FP8/6/4: dequant by block scale, exact product, accumulate either in an ideal
           wide accumulator ("exact") or with fp32 RNE per add ("fp32")

The two accumulation modes bound the interval any real accumulator lands in,
which is exactly what the verification harness needs.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "dequant",
    "gemm_int8",
    "gemm_blockfloat",
    "gemm_reference",
    "QuantMatmul",
]


def dequant(q: np.ndarray, scale, block: "int | None") -> np.ndarray:
    """Expand codes to real values. ``q`` is (..., K); ``scale`` is (...,).

    ``block=None`` means one scalar/elementwise scale; otherwise one scale per
    ``block`` elements along the last axis, in the same order ``quant_per_block``
    produced them.
    """
    x = np.asarray(q, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if block is None:
        return x * scale

    k = x.shape[-1]
    lead = x.shape[:-1]
    nb = (k + block - 1) // block
    pad = nb * block - k
    if pad:
        x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)])
    xb = x.reshape(*lead, nb, block) * scale[..., np.newaxis]
    return xb.reshape(*lead, nb * block)[..., :k]


def gemm_int8(a_codes: np.ndarray, w_codes: np.ndarray, *,
              a_scale=1.0, w_scale=1.0,
              a_block: "int | None" = None, w_block: "int | None" = None,
              out_dtype=np.float64) -> np.ndarray:
    """Y = A @ W.T with int8 codes, exact int32 accumulation, then scaling.

    ``a_codes`` (M,K), ``w_codes`` (N,K).  Scales may be scalar, per-row, or
    per-block along K (as produced by ``precision.quant_int``).
    """
    a = np.asarray(a_codes, dtype=np.int64)
    w = np.asarray(w_codes, dtype=np.int64)
    assert a.ndim == 2 and w.ndim == 2, "gemm_int8 expects 2-D operands"
    assert a.shape[1] == w.shape[1], "K mismatch"

    # Exact: int8*int8 fits int16; K-term sum fits int32 while K <= 2^23.
    acc = a @ w.T
    if acc.size and np.max(np.abs(acc)) >= 2**31:
        raise OverflowError("int32 accumulator would overflow; split K")

    if a_block is None and w_block is None:
        return (acc.astype(np.float64) * np.asarray(a_scale, np.float64)
                * np.asarray(w_scale, np.float64)).astype(out_dtype)

    a_real = dequant(a, a_scale, a_block)
    w_real = dequant(w, w_scale, w_block)
    return (a_real @ w_real.T).astype(out_dtype)


def gemm_blockfloat(a_q, a_scale, w_q, w_scale, *,
                    a_block=None, w_block=None,
                    accum: str = "exact", out_dtype=np.float64) -> np.ndarray:
    """Microscaled float GEMM: Y = A @ W.T.

    Products are exact in fp32 for every format up to fp8 (a 4-bit mantissa
    times a 4-bit mantissa is an 8-bit mantissa), so the golden model computes
    products in float64 and only the *accumulation* strategy varies:

      "exact" -> float64 sum, one final rounding (ideal wide accumulator)
      "fp32"  -> sequential float32 additions with RNE (realistic narrow tree)
    """
    a = dequant(a_q, a_scale, a_block)     # (M,K) float64
    w = dequant(w_q, w_scale, w_block)     # (N,K) float64

    if accum == "exact":
        return (a @ w.T).astype(out_dtype)
    if accum != "fp32":
        raise ValueError(f"unknown accum mode {accum!r}")

    a32 = a.astype(np.float32)
    w32 = w.astype(np.float32)
    acc = np.zeros((a.shape[0], w.shape[0]), dtype=np.float32)
    for k in range(a.shape[1]):
        # product is exact in fp32; the add is the only rounding point
        acc = acc + np.multiply.outer(a32[:, k], w32[:, k]).astype(np.float32)
    return acc.astype(out_dtype)


def gemm_reference(a: np.ndarray, w: np.ndarray, out_dtype=np.float64) -> np.ndarray:
    """Unquantised reference: Y = A @ W.T in float64."""
    return (np.asarray(a, np.float64) @ np.asarray(w, np.float64).T).astype(out_dtype)


class QuantMatmul:
    """Bundle of codes+scales so a layer can be carried through the pipeline."""

    __slots__ = ("q", "scale", "block", "fmt", "bits")

    def __init__(self, q, scale, block, fmt, bits):
        self.q = q
        self.scale = scale
        self.block = block
        self.fmt = fmt
        self.bits = bits

    def dequant(self) -> np.ndarray:
        return dequant(self.q, self.scale, self.block)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"QuantMatmul({self.fmt}, bits={self.bits}, block={self.block}, shape={self.q.shape})"
