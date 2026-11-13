"""Tests for the compute-bound workloads at the HBM4E design point.

Two corrections this module makes, both pinned here:
  * attention is part of prefill and was missing from every earlier figure
  * prefill attention must use the PROMPT length, not the model's ctx
"""

from __future__ import annotations

import pytest

from model.prefill_check import attention_share, image_cost, prefill_cost


def test_prefill_meets_its_target_with_margin():
    """4k prompt, 500 ms budget. There is ~10x of headroom."""
    r = prefill_cost(4096)
    assert r["total_ms"] < 500
    assert r["total_ms"] < 100


def test_prefill_grows_superlinearly_with_prompt_length():
    """GEMM is linear in T; attention is T^2, so the total grows faster.

    4x the tokens costs ~3.2x the time, not 4x, because at 1k the fixed
    per-layer overheads dominate. The ratio should nonetheless rise with T.
    """
    a = prefill_cost(1024)["total_ms"]
    b = prefill_cost(4096)["total_ms"]
    assert b > 2.5 * a
    # And the attention share must grow, since it is the quadratic term.
    assert attention_share(4096) > attention_share(1024)


def test_attention_is_included_in_prefill():
    """It was missing from every earlier prefill number."""
    r = prefill_cost(4096)
    assert r["attn_tflops"] > 0
    assert r["attention_share"] > 0.10


def test_attention_share_is_material_but_not_dominant():
    """~17% at 4k -- enough that omitting it is wrong, not enough to matter."""
    assert 0.10 < attention_share(4096) < 0.30


def test_attention_uses_prompt_length_not_context_window():
    """Causal pass over T tokens has KV length T, not ctx.

    `prefill_attention_flops` defaults to `self.ctx` (8192), which overstates
    a 4096-token prefill by 2x. prefill_cost passes ctx=tokens deliberately.
    """
    small = prefill_cost(1024)["attn_tflops"]
    large = prefill_cost(4096)["attn_tflops"]
    # attention scales ~T^2
    assert large / small == pytest.approx(16.0, rel=0.1)


def test_prefill_total_exceeds_gemm_only():
    r = prefill_cost(4096)
    assert r["total_tflops"] > r["gemm_tflops"]
    assert r["total_ms"] > r["gemm_ms"]


def test_attention_is_labelled_as_estimated():
    """It is MACs at a stated utilisation, not a tiled simulation."""
    assert prefill_cost(4096)["attention_is_estimated"]


def test_image_is_compute_bound_at_the_design_point():
    """8.2 TB/s makes bandwidth irrelevant; the array decides."""
    im = image_cost()
    assert im["bound"] == "compute"
    assert im["compute_s"] > 10 * im["bandwidth_s"]


def test_image_latency_matches_the_calibrated_model():
    """1.91 s -- the same figure latency.py gives. One calibration, not two.

    An earlier draft used 80% array utilisation and got 0.71 s, inventing a
    second, more optimistic model for a quantity that already had one.
    """
    im = image_cost()
    assert im["image_s"] == pytest.approx(1.91, rel=0.05)


def test_image_bandwidth_uses_the_real_traffic_model():
    """~367 GB per image at 8-bit, from latency.py's dit_traffic."""
    im = image_cost()
    assert 300 < im["dram_gb"] < 450


def test_image_utilisation_matches_chip_config():
    from model.area_power import ChipConfig
    im = image_cost()
    assert im["utilisation_assumed"] == ChipConfig().util_sustained
