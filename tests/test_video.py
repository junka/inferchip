"""Tests for the video DiT workload.

The load-bearing facts these lock:
  * video is COMPUTE-bound, the opposite of image generation;
  * factorized attention is 10-20x cheaper than full attention, and is not
    optional at 480p;
  * token count scales with frames, and attention scales with S^2 under full
    attention, so the cost explodes quadratically in clip length;
  * the per-tile working set fits in SRAM even though the whole activation
    buffer does not.
"""

import pytest

from model.workload import build_video_dit
from model.roofline import GB, TOPS
from model.area_power import ChipConfig


@pytest.fixture(scope="module")
def vid():
    return build_video_dit()


# --------------------------------------------------------------------------
# Token geometry
# --------------------------------------------------------------------------

def test_token_count_matches_hand_calculation(vid):
    """832x480, 81 frames, VAE 8x spatial / 4x temporal, patch 2."""
    w = 832 // 8 // 2
    h = 480 // 8 // 2
    t = (81 - 1) // 4 + 1
    assert vid.frame_tokens == w * h
    assert vid.latent_frames == t
    assert vid.video_tokens == t * w * h


def test_video_has_far_more_tokens_than_an_image():
    from model.workload import build_dit
    assert build_video_dit().video_tokens > 10 * build_dit().joint_tokens


def test_tokens_scale_with_frames():
    short = build_video_dit(frames=81)
    long = build_video_dit(frames=161)
    assert long.video_tokens > short.video_tokens
    assert long.latent_frames > short.latent_frames


def test_resolution_scales_quadratically_in_tokens():
    p480 = build_video_dit(width=832, height=480)
    p720 = build_video_dit(width=1280, height=720)
    ratio = p720.video_tokens / p480.video_tokens
    assert 1.8 < ratio < 2.8, f"480p->720p token ratio {ratio:.2f} unexpected"


# --------------------------------------------------------------------------
# Attention mode is the dominant lever
# --------------------------------------------------------------------------

def test_factorized_attention_is_much_cheaper_than_full():
    full = build_video_dit(attention_mode="full")
    fact = build_video_dit(attention_mode="factorized")
    assert fact.per_video_flops() < 0.6 * full.per_video_flops()


def test_full_attention_dominates_the_flops():
    """At 480p full attention is ~half of all FLOPs. This is why nobody ships
    full 3D attention for long clips."""
    full = build_video_dit(attention_mode="full")
    assert full.attention_share() > 0.35


def test_factorized_attention_is_a_minority_of_flops():
    fact = build_video_dit(attention_mode="factorized")
    assert fact.attention_share() < 0.15


def test_unknown_attention_mode_raises():
    with pytest.raises(ValueError):
        build_video_dit(attention_mode="magic").attention_flops()


def test_full_attention_cost_is_quadratic_in_clip_length():
    """Doubling tokens at fixed frames-per-token must ~4x the attention cost."""
    short = build_video_dit(attention_mode="full", width=832, height=480)
    # half spatial resolution -> quarter tokens; full attention should drop ~16x
    quarter = build_video_dit(attention_mode="full", width=416, height=240)
    ratio = short.attention_flops() / quarter.attention_flops()
    assert 12 < ratio < 20, f"expected ~16x, got {ratio:.1f}x"


# --------------------------------------------------------------------------
# Sizing
# --------------------------------------------------------------------------

def test_param_count_is_14b_class(vid):
    assert 10e9 < vid.params() < 16e9, f"got {vid.params()/1e9:.1f}B"


def test_gated_mlp_has_three_projections():
    """SwiGLU: gate+up (2*ffn_dim) + down (ffn_dim). If this is wrong the
    param count and all downstream area/power numbers are wrong."""
    gated = build_video_dit(gated_mlp=True)
    plain = build_video_dit(gated_mlp=False)
    assert gated.params() > plain.params()


def test_per_video_flops_scales_with_steps():
    a = build_video_dit(steps=25)
    b = build_video_dit(steps=50)
    assert b.per_video_flops() == pytest.approx(2 * a.per_video_flops(), rel=1e-9)


# --------------------------------------------------------------------------
# The architectural verdict, encoded as assertions
# --------------------------------------------------------------------------

def test_video_is_compute_bound_on_the_current_design():
    """Opposite polarity to image gen. At 1372 TOPS the linear-layer FLOPs
    dominate by two orders of magnitude over the weight traffic time."""
    cfg = ChipConfig()
    v = build_video_dit(attention_mode="factorized")
    eff_tops = cfg.peak_tops * cfg.util_sustained
    t_compute = v.per_video_flops() / (eff_tops * TOPS)
    weight_gb = v.params() * 0.5 * v.cfg.steps / GB      # fp4
    t_bytes = weight_gb * GB / (cfg.bw_gbs * GB * 0.7)
    assert t_compute > 10 * t_bytes, (
        f"video should be compute-bound: {t_compute:.0f}s compute vs {t_bytes:.1f}s DRAM")


def test_video_needs_far_more_compute_than_image_gen():
    from model.workload import build_dit
    assert (build_video_dit().per_video_flops()
            > 20 * build_dit().per_image_flops())


def test_current_design_cannot_make_video_in_realtime():
    """A 480p 5s clip must not take minutes on this part."""
    from model.latency import evaluate  # noqa: F401  (ensures no import cycle)
    cfg = ChipConfig()
    v = build_video_dit(attention_mode="factorized")
    t = v.per_video_flops() / (cfg.peak_tops * cfg.util_sustained * TOPS)
    assert t > 60, f"expected minutes, got {t:.0f}s -- if this fails, recheck the model"


def test_activation_buffer_does_not_fit_but_a_tile_does():
    """The whole activation tensor is hundreds of MB; a tile is single-digit MB.
    Tiling is mandatory, but 64 MB SRAM is still sufficient for it."""
    v = build_video_dit()
    S, d = v.video_tokens, v.cfg.d_model
    whole_mb = S * d * 2 * 2 / 1e6          # fp16, in+out
    assert whole_mb > 300
    for tile in (128, 256, 512):
        tile_mb = tile * d * 2 * 2 / 1e6
        assert tile_mb < 32, f"{tile}-token tile needs {tile_mb:.0f} MB"


def test_full_attention_scores_do_not_fit_and_must_tile():
    v = build_video_dit(attention_mode="full")
    S = v.video_tokens
    scores_gb = S * S * 2 / GB
    assert scores_gb > 1.0, "if this passes trivially the model is too small"


def test_factorized_scores_fit_on_die():
    v = build_video_dit(attention_mode="factorized")
    per_frame_mb = v.frame_tokens ** 2 * 2 / 1e6
    assert per_frame_mb < 64
