"""Tests for precision.py.  These lock the numeric contract the RTL must honour."""

import numpy as np
import pytest

from model.precision import (
    BF16,
    FP4_E2M1,
    FP6_E3M2,
    FP8_E4M3,
    FP8_E5M2,
    FP16,
    bits_of,
    quant_int,
    quant_per_block,
    quant_per_channel,
    quant_per_tensor,
    representable_values,
    round_to_format,
)

FORMATS = [FP16, BF16, FP8_E4M3, FP8_E5M2, FP6_E3M2, FP4_E2M1]


@pytest.mark.parametrize("fmt", FORMATS)
def test_output_is_on_the_grid(fmt):
    """Every rounded value must be exactly representable in the format."""
    grid = representable_values(fmt)
    x = np.linspace(-1.1 * fmt.max_finite, 1.1 * fmt.max_finite, 20001)
    q = round_to_format(x, fmt)
    idx = np.searchsorted(grid, np.abs(q))
    idx = np.clip(idx, 1, len(grid) - 1)
    best = np.minimum(np.abs(grid[idx] - np.abs(q)), np.abs(grid[idx - 1] - np.abs(q)))
    assert np.max(best) == 0.0


@pytest.mark.parametrize("fmt", FORMATS)
def test_zero_and_saturation(fmt):
    assert round_to_format(0.0, fmt) == 0.0
    # Saturate only beyond the format's own range (bf16 can hold 1e30).
    assert round_to_format(10 * fmt.max_finite, fmt) == fmt.max_finite
    assert round_to_format(-10 * fmt.max_finite, fmt) == -fmt.max_finite
    assert round_to_format(np.inf, fmt) == fmt.max_finite
    assert round_to_format(-np.inf, fmt) == -fmt.max_finite
    assert round_to_format(np.nan, fmt) == 0.0


@pytest.mark.parametrize("fmt", FORMATS)
def test_no_value_exceeds_max_finite(fmt):
    x = np.random.default_rng(0).normal(0, 10 * fmt.max_finite, 100000)
    q = round_to_format(x, fmt)
    assert np.all(np.abs(q) <= fmt.max_finite)
    assert np.all(np.isfinite(q))


def test_round_to_nearest_even():
    """2.5 -> 2, 3.5 -> 4 (RNE), not 3/4 by truncation nor always-up."""
    # FP16 has plenty of mantissa; use a format where tie points are easy.
    f = FP8_E4M3  # mbits=3
    # Within exponent band [1,2), spacing is 2^-3 = 0.125.  Ties at .0625 offsets.
    assert round_to_format(1.0 + 3 * 0.125, f) == 1.375
    # 1.0625 is a tie between 1.0 (even mantissa 0) and 1.125 (odd) -> 1.0
    assert round_to_format(1.0625, f) == 1.0
    # 1.1875 tie between 1.125(odd) and 1.25(even) -> 1.25
    assert round_to_format(1.1875, f) == 1.25


@pytest.mark.parametrize("fmt", FORMATS)
def test_subnormals_are_representable(fmt):
    sub = fmt.min_subnormal
    q = round_to_format(sub, fmt)
    assert q == sub
    # Half a subnormal rounds to 0 or 1 ulp (RNE), never to garbage.
    q2 = round_to_format(sub * 0.6, fmt)
    assert q2 in (0.0, sub)


def test_fp8_e4m3_range():
    assert FP8_E4M3.max_finite == 448.0
    assert round_to_format(500.0, FP8_E4M3) == 448.0
    assert round_to_format(-500.0, FP8_E4M3) == -448.0


def test_fp4_e2m1_grid():
    """FP4 E2M1 has exactly 16 codes: 0, +-0.5,1,1.5,2,3,4,6."""
    pos = representable_values(FP4_E2M1)
    assert np.allclose(pos, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def test_quant_per_tensor_roundtrip():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 3, (64, 64))
    q, scale = quant_per_tensor(x, FP8_E4M3)
    assert abs(scale * FP8_E4M3.max_finite - np.max(np.abs(x))) < 1e-6
    rel = np.linalg.norm(q - x) / np.linalg.norm(x)
    assert rel < 0.03  # fp8 e4m3 per-tensor on gaussian data


def test_quant_per_channel_is_better_than_per_tensor():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (128, 128))
    x[::2] *= 100.0  # heavy per-row scale spread
    q_t, _ = quant_per_tensor(x, FP8_E4M3)
    q_c, _ = quant_per_channel(x, FP8_E4M3)
    err_t = np.linalg.norm(q_t - x) / np.linalg.norm(x)
    err_c = np.linalg.norm(q_c - x) / np.linalg.norm(x)
    assert err_c < err_t


def test_quant_per_block_pow2_scale():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (16, 256))
    q, scale = quant_per_block(x, FP4_E2M1, block=32, scale_fmt="pow2")
    assert scale.shape == (16, 8)
    # E8M0: every scale must be an exact power of two.
    mant = np.log2(scale)
    assert np.allclose(mant, np.round(mant))
    err = np.linalg.norm(q - x) / np.linalg.norm(x)
    assert err < 0.25


def test_quant_per_block_shapes_match_with_padding():
    rng = np.random.default_rng(4)
    for k in (32, 100, 129):
        x = rng.normal(0, 1, (8, k))
        q, scale = quant_per_block(x, FP8_E4M3, block=32)
        assert q.shape == x.shape
        assert scale.shape == (8, (k + 31) // 32)


def test_quant_int_symmetric_no_positive_clamp():
    """Symmetric int quant must use qmax, never 2^(bits-1) (no +127 asymmetry)."""
    x = np.array([[1.0, -1.0, 0.5, -0.5]])
    q, scale = quant_int(x, 8)
    assert q.max() == 127
    assert q.min() == -127
    assert scale == pytest.approx(1 / 127)


def test_quant_int_per_group():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, (4, 128))
    q, scale = quant_int(x, 4, block=32)
    assert q.shape == (4, 128)
    assert scale.shape == (4, 4)
    assert q.min() >= -7 and q.max() <= 7


def test_bits_of():
    assert bits_of(FP16) == 16
    assert bits_of(FP8_E4M3) == 8
    assert bits_of(FP4_E2M1) == 4
    assert bits_of(8) == 8
    assert bits_of("fp8_e4m3") == 8
