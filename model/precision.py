"""Numeric-format emulation for the infchip inference accelerator.

This module is the *numeric contract* between the software model and the future
RTL.  Every quantizer here is bit-faithful to a plausible hardware datapath:

  * round-to-nearest-even (banker's rounding), never truncation
  * saturation to max-finite, never NaN propagation out of the quantizer
  * subnormals with a shared minimum exponent
  * per-tensor / per-channel / per-block (microscaling, MX & NV) scaling

Formats the target workload needs:

  FP16   e5m10  max 65504      reference / non-quantised path
  BF16   e8m7   max 3.39e38    training-free fallback
  FP8    e4m3   max 448        weights, activations, KV cache   (OCP FP8)
  FP8    e5m2   max 57344      legacy / gradient path
  FP6    e3m2   max 28         optional middle tier
  FP6    e2m3   max 7.5        optional middle tier
  FP4    e2m1   max 6          expert weights, microscaled      (MXFP4 / NVFP4)
  INT8   symmetric, per-channel or per-block
  INT4   symmetric, per-group

Varaint point: the ``*_codes`` functions return the *stored codes* (before
scaling) so the GEMM model can exercise exactly what the hardware holds.
The ``quant_*`` convenience functions return already-dequantised values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "FloatFormat",
    "FP16",
    "BF16",
    "FP8_E4M3",
    "FP8_E5M2",
    "FP6_E3M2",
    "FP6_E2M3",
    "FP4_E2M1",
    "round_to_format",
    "representable_values",
    "quant_per_tensor",
    "quant_per_channel",
    "quant_per_block",
    "quant_int",
    "quant_blockfloat",
    "quant_tensor_codes",
    "quant_channel_codes",
    "bits_of",
]


@dataclass(frozen=True)
class FloatFormat:
    """An IEEE-like float with ``ebits`` exponent and ``mbits`` mantissa bits."""

    name: str
    ebits: int
    mbits: int
    max_finite: float
    has_inf: bool = False

    @property
    def bias(self) -> int:
        return (1 << (self.ebits - 1)) - 1

    @property
    def min_normal(self) -> float:
        return 2.0 ** (1 - self.bias)

    @property
    def min_subnormal(self) -> float:
        return 2.0 ** (1 - self.bias - self.mbits)

    @property
    def emax(self) -> int:
        """Unbiased exponent of the largest finite value."""
        return (1 << self.ebits) - 1 - self.bias - (1 if self.has_inf else 0)

    @property
    def storage_bits(self) -> int:
        return 1 + self.ebits + self.mbits

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.name}(e{self.ebits}m{self.mbits})"


FP16 = FloatFormat("fp16", 5, 10, 65504.0, has_inf=True)
BF16 = FloatFormat("bf16", 8, 7, 3.3895313892515355e38, has_inf=True)
FP8_E4M3 = FloatFormat("fp8_e4m3", 4, 3, 448.0, has_inf=False)
FP8_E5M2 = FloatFormat("fp8_e5m2", 5, 2, 57344.0, has_inf=True)
FP6_E3M2 = FloatFormat("fp6_e3m2", 3, 2, 28.0, has_inf=False)
FP6_E2M3 = FloatFormat("fp6_e2m3", 2, 3, 7.5, has_inf=False)
FP4_E2M1 = FloatFormat("fp4_e2m1", 2, 1, 6.0, has_inf=False)

BY_NAME = {f.name: f for f in (FP16, BF16, FP8_E4M3, FP8_E5M2, FP6_E3M2, FP6_E2M3, FP4_E2M1)}


def bits_of(fmt: "FloatFormat | int | str") -> int:
    """Storage width in bits for a float format, an int width, or a name."""
    if isinstance(fmt, FloatFormat):
        return fmt.storage_bits
    if isinstance(fmt, int):
        return fmt
    return BY_NAME[fmt].storage_bits


def _as_float(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def round_to_format(x, fmt: FloatFormat) -> np.ndarray:
    """Round ``x`` onto the exact grid of ``fmt`` (RNE, saturating)."""
    x = _as_float(x)
    sign = np.where(np.isnan(x), 0.0, np.sign(x))
    a = np.abs(x)

    # Deterministic handling of non-finite inputs: saturate, never poison.
    a = np.where(np.isnan(a), 0.0, a)
    a = np.where(np.isinf(a), fmt.max_finite, a)

    # Normal grid: a = m * 2^e with m in [0.5, 1).  The leading bit is implicit,
    # so the stored mantissa holds mbits bits *after* it: scale m by 2^(mbits+1).
    m, e = np.frexp(a)
    q = np.ldexp(np.rint(np.ldexp(m, fmt.mbits + 1)), e - fmt.mbits - 1)

    # Subnormal grid: fixed spacing 2^(1-bias-mbits).  np.rint is RNE.
    shift = 1 - fmt.bias - fmt.mbits
    sub = np.ldexp(np.rint(np.ldexp(a, -shift)), shift)
    q = np.where(a < fmt.min_normal, sub, q)

    q = np.minimum(q, fmt.max_finite)
    return sign * q


def representable_values(fmt: FloatFormat) -> np.ndarray:
    """All distinct finite magnitudes of ``fmt``, ascending (for tests/debug)."""
    vals = set()
    for e in range(0, 1 << fmt.ebits):
        for m in range(0, 1 << fmt.mbits):
            if e == 0:
                v = np.ldexp(float(m), 1 - fmt.bias - fmt.mbits)
            else:
                v = np.ldexp(1.0 + m / float(1 << fmt.mbits), e - fmt.bias)
            if 0.0 <= v <= fmt.max_finite:
                vals.add(float(v))
    return np.array(sorted(vals))


def _pow2_scale(scale: np.ndarray) -> np.ndarray:
    """Round a scale up to the next power of two (MX E8M0 convention)."""
    return np.exp2(np.ceil(np.log2(np.maximum(scale, 1e-38))))


def _apply_scale(scale: np.ndarray, scale_fmt) -> np.ndarray:
    """Optional constraint on the scale itself (MX E8M0 or an FP8 type)."""
    if scale_fmt == "pow2":
        return _pow2_scale(scale)
    if isinstance(scale_fmt, FloatFormat):
        s = round_to_format(scale, scale_fmt)
        return np.where(s > 0, s, 1.0)
    return scale


# --------------------------------------------------------------------------
# Codes-returning quantisers (what the hardware stores)
# --------------------------------------------------------------------------

def quant_tensor_codes(x, fmt: FloatFormat):
    """Per-tensor scale. Returns (codes, scale) with scalar scale."""
    x = _as_float(x)
    amax = float(np.max(np.abs(x))) if x.size else 0.0
    scale = amax / fmt.max_finite if amax > 0 else 1.0
    return round_to_format(x / scale, fmt), scale


def quant_channel_codes(x, fmt: FloatFormat, axis: int = -1, scale_fmt=None):
    """One scale per slice along ``axis``. Returns (codes, scale)."""
    x = _as_float(x)
    amax = np.max(np.abs(x), axis=axis, keepdims=True)
    scale = np.where(amax > 0, amax / fmt.max_finite, 1.0)
    scale = _apply_scale(scale, scale_fmt)
    return round_to_format(x / scale, fmt), np.squeeze(scale, axis=axis)


def quant_blockfloat(x, fmt: FloatFormat, block: int, scale_fmt=None, axis: int = -1):
    """Microscaling: one scale per ``block`` elements along ``axis``.

    ``scale_fmt``:
      * ``None``      -> exact fp64 block scale (upper bound on quality)
      * ``"pow2"``    -> E8M0 shared exponent (MXFP4 / MXFP8, OCP MX spec)
      * a FloatFormat -> e.g. ``FP8_E4M3`` (NVFP4)

    Returns ``(codes, scale)``; ``scale`` has ``axis`` removed.
    """
    x = _as_float(x)
    x = np.moveaxis(x, axis, -1)
    k = x.shape[-1]
    pad = (-k) % block
    if pad:
        pw = [(0, 0)] * x.ndim
        pw[-1] = (0, pad)
        x = np.pad(x, pw)

    lead = x.shape[:-1]
    xb = x.reshape(*lead, -1, block)
    amax = np.max(np.abs(xb), axis=-1, keepdims=True)
    scale = np.where(amax > 0, amax / fmt.max_finite, 1.0)
    scale = _apply_scale(scale, scale_fmt)

    codes = round_to_format(xb / scale, fmt)
    codes = codes.reshape(*lead, -1)
    if pad:
        codes = codes[..., :k]

    return np.moveaxis(codes, -1, axis), np.squeeze(scale, axis=-1)


# --------------------------------------------------------------------------
# Convenience wrappers returning dequantised values
# --------------------------------------------------------------------------

def quant_per_tensor(x, fmt: FloatFormat):
    """Symmetric per-tensor scaling + rounding. Returns (dequantised, scale)."""
    q, scale = quant_tensor_codes(x, fmt)
    return q * scale, scale


def quant_per_channel(x, fmt: FloatFormat, axis: int = -1, scale_fmt=None):
    """One scale per slice along ``axis``. Returns (dequantised, scale)."""
    q, scale = quant_channel_codes(x, fmt, axis=axis, scale_fmt=scale_fmt)
    if axis == -1:
        return q * np.expand_dims(scale, -1), scale
    return q * np.expand_dims(scale, axis), scale


def quant_per_block(x, fmt: FloatFormat, block: int, scale_fmt=None, axis: int = -1):
    """Microscaling convenience wrapper. Returns (dequantised, scale)."""
    q, scale = quant_blockfloat(x, fmt, block, scale_fmt=scale_fmt, axis=axis)
    x = np.moveaxis(np.asarray(q, np.float64), axis, -1)
    k = x.shape[-1]
    lead = x.shape[:-1]
    nb = (k + block - 1) // block
    pad = nb * block - k
    if pad:
        x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)])
    xb = x.reshape(*lead, nb, block) * scale[..., np.newaxis]
    out = xb.reshape(*lead, nb * block)[..., :k]
    return np.moveaxis(out, -1, axis), scale


def quant_int(x, bits: int, block: "int | None" = None, axis: int = -1):
    """Symmetric integer quantisation. Returns (int codes, scale).

    With ``block=None`` the scale is a scalar (per-tensor); otherwise one scale
    per ``block`` elements along ``axis`` (per-group / per-channel style).
    Codes are int32 in ``[-2^(bits-1)+1, 2^(bits-1)-1]``.
    """
    x = _as_float(x)
    qmax = (1 << (bits - 1)) - 1
    x = np.moveaxis(x, axis, -1)

    if block is None:
        amax = float(np.max(np.abs(x))) if x.size else 0.0
        scale = amax / qmax if amax > 0 else 1.0
        q = np.clip(np.rint(x / scale), -qmax, qmax).astype(np.int32)
        return np.moveaxis(q, -1, axis), scale

    k = x.shape[-1]
    pad = (-k) % block
    if pad:
        pw = [(0, 0)] * x.ndim
        pw[-1] = (0, pad)
        x = np.pad(x, pw)
    lead = x.shape[:-1]
    xb = x.reshape(*lead, -1, block)

    amax = np.max(np.abs(xb), axis=-1, keepdims=True)
    scale = np.where(amax > 0, amax / qmax, 1.0)
    q = np.clip(np.rint(xb / scale), -qmax, qmax).astype(np.int32)
    q = q.reshape(*lead, -1)
    if pad:
        q = q[..., :k]
    return np.moveaxis(q, -1, axis), np.squeeze(scale, axis=-1)
