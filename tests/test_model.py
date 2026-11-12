"""Tests for the GEMM golden model and the workload/roofline accounting."""

import numpy as np
import pytest

from model.kernels import dequant, gemm_blockfloat, gemm_int8, gemm_reference
from model.precision import (
    FP4_E2M1,
    FP8_E4M3,
    FP16,
    quant_blockfloat,
    quant_channel_codes,
    quant_int,
    round_to_format,
)
from model.roofline import GB, model_memory, roofline
from model.workload import build_dit, build_moe_llm


# --------------------------------------------------------------------------
# dequant
# --------------------------------------------------------------------------

def test_dequant_roundtrips_per_block_along_k():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.02, (64, 256))          # (N, K), K innermost
    q, s = quant_blockfloat(w, FP8_E4M3, block=32)
    assert q.shape == w.shape
    assert s.shape == (64, 8)
    re = dequant(q, s, 32)
    assert re.shape == w.shape
    err = np.linalg.norm(re - w) / np.linalg.norm(w)
    assert err < 0.03


def test_dequant_handles_k_not_divisible_by_block():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 1, (8, 100))
    q, s = quant_blockfloat(w, FP4_E2M1, block=32)
    assert s.shape == (8, 4)
    re = dequant(q, s, 32)
    assert re.shape == (8, 100)


# --------------------------------------------------------------------------
# GEMM numerics
# --------------------------------------------------------------------------

def test_int8_gemm_is_exact_against_fp64():
    rng = np.random.default_rng(2)
    a = rng.integers(-128, 128, (32, 64), dtype=np.int8)
    w = rng.integers(-128, 128, (48, 64), dtype=np.int8)
    got = gemm_int8(a, w, a_scale=0.5, w_scale=0.25)
    want = (a.astype(np.float64) @ w.astype(np.float64).T) * 0.125
    assert np.array_equal(got, want)


def test_int8_gemm_detects_accumulator_overflow():
    a = np.full((1, 1 << 24), 127, dtype=np.int8)
    w = np.full((1, 1 << 24), 127, dtype=np.int8)
    with pytest.raises(OverflowError):
        gemm_int8(a, w)


def test_int8_gemm_with_per_block_scales():
    rng = np.random.default_rng(3)
    a = rng.integers(-8, 8, (4, 64), dtype=np.int32)
    w = rng.integers(-8, 8, (16, 64), dtype=np.int32)
    a_s = np.full((4, 2), 0.1)
    w_s = np.full((16, 2), 0.2)
    got = gemm_int8(a, w, a_scale=a_s, w_scale=w_s, a_block=32, w_block=32)
    want = dequant(a, a_s, 32) @ dequant(w, w_s, 32).T
    assert np.allclose(got, want, rtol=0, atol=1e-12)


def test_blockfloat_exact_vs_fp32_accumulator_agree():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, (16, 256))
    w = rng.normal(0, 0.02, (64, 256))
    qx, sx = quant_blockfloat(x, FP8_E4M3, block=32)
    qw, sw = quant_blockfloat(w, FP8_E4M3, block=32)

    exact = gemm_blockfloat(qx, sx, qw, sw, a_block=32, w_block=32, accum="exact")
    fp32 = gemm_blockfloat(qx, sx, qw, sw, a_block=32, w_block=32, accum="fp32")
    rel = np.linalg.norm(fp32 - exact) / np.linalg.norm(exact)
    assert rel < 1e-5

    want = dequant(qx, sx, 32) @ dequant(qw, sw, 32).T
    assert np.allclose(exact, want, rtol=1e-12)


def test_fp16_gemm_matches_reference_closely():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, (32, 128))
    w = rng.normal(0, 1, (64, 128))
    qa = round_to_format(a, FP16)
    qw = round_to_format(w, FP16)
    got = gemm_reference(qa, qw)
    ref = gemm_reference(a, w)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-3


def test_fp4_mxfp4_error_is_bounded_but_large():
    """MXFP4 with per-32 block pow2 scales: ~10-20% relative error on gaussians."""
    rng = np.random.default_rng(6)
    x = rng.normal(0, 1, (64, 512))
    q, s = quant_blockfloat(x, FP4_E2M1, block=32, scale_fmt="pow2")
    re = dequant(q, s, 32)
    err = np.linalg.norm(re - x) / np.linalg.norm(x)
    assert 0.05 < err < 0.30


# --------------------------------------------------------------------------
# Workload accounting
# --------------------------------------------------------------------------

def test_moe_param_count_is_40b_class():
    llm = build_moe_llm()
    total = llm.total_params()
    assert 35e9 < total < 45e9, f"expected 40B class, got {total / 1e9:.1f}B"
    ratio = llm.active_params() / total
    assert 0.07 < ratio < 0.20, f"active ratio {ratio:.3f} outside sparse range"


def test_moe_active_params_include_every_layer():
    llm = build_moe_llm()
    c = llm.cfg
    expect_experts_and_router = c.n_layers * (
        c.top_k * 3 * c.d_model * c.expert_ffn
        + c.shared_experts * 3 * c.d_model * c.expert_ffn
        + c.d_model * c.n_experts
    )
    assert llm.active_params() > expect_experts_and_router


def test_total_params_decompose():
    llm = build_moe_llm()
    total = llm.total_params()
    parts = (llm.expert_params() + llm.shared_params()
             + llm.attention_params() + llm.dense_params())
    assert total == parts


def test_decode_layers_are_gemv_shaped():
    llm = build_moe_llm()
    layers = llm.decode_layers()
    assert len(layers) > 0
    for layer in layers:
        assert layer.m == llm.batch
        assert layer.macs > 0


def test_kv_cache_scales_linearly_with_context():
    llm = build_moe_llm()
    a = llm.kv_bytes(bits=8, ctx=4096)
    b = llm.kv_bytes(bits=8, ctx=8192)
    assert b == pytest.approx(2 * a)


def test_kv_cache_formula():
    llm = build_moe_llm()
    c = llm.cfg
    expect_elems = 2 * c.n_layers * c.n_kv_heads * c.head_dim * 8192 * llm.batch
    assert llm.kv_bytes(bits=8, ctx=8192) == pytest.approx(expect_elems)


def test_dit_param_count_is_12b_class():
    dit = build_dit()
    assert 10e9 < dit.params() < 13e9, f"expected ~11.5B, got {dit.params() / 1e9:.1f}B"


def test_dit_tokens_1024_image():
    dit = build_dit()
    assert dit.image_tokens == 1024
    assert dit.joint_tokens == 1024 + 512


def test_dit_flops_in_expected_range():
    dit = build_dit()
    flops = dit.per_image_flops()
    assert 500e12 < flops < 1200e12, f"got {flops / 1e12:.0f} TFLOP"


# --------------------------------------------------------------------------
# Roofline
# --------------------------------------------------------------------------

def test_decode_is_bandwidth_bound_prefill_is_compute_bound():
    llm = build_moe_llm()
    dec = roofline(llm.decode_layers(), weight_bits=8, peak_tops=1000, peak_bw_gbs=1600)
    pre = roofline(llm.prefill_layers(), weight_bits=8, peak_tops=1000, peak_bw_gbs=1600)
    assert dec["bound"] == "bandwidth"
    assert dec["arithmetic_intensity"] < 10
    assert pre["bound"] == "compute"
    assert pre["arithmetic_intensity"] > 100


def test_roofline_time_matches_bound():
    llm = build_moe_llm()
    r = roofline(llm.decode_layers(), weight_bits=4, peak_tops=1000, peak_bw_gbs=1000)
    assert r["bound"] == "bandwidth"
    assert r["time_s"] == pytest.approx(r["bytes"] / (1000 * GB), rel=1e-9)


def test_model_memory_fp4_fits_24gb():
    llm = build_moe_llm()
    m = model_memory(llm, weight_bits=4, kv_bits=8)
    assert m.weights / GB < 22
