"""Tests for the real-time streaming video model.

The load-bearing claims these lock:
  * 30 pixel fps with a 4x temporal VAE is only 7.5 network evaluations/s;
  * cost is linear in diffusion steps and dominates everything;
  * temporal attention must be windowed (causal, bounded) or cost never
    converges;
  * at 1 step the requirement lands on the existing part; at 2 it does not.
"""

import pytest

from model.streaming import (
    MAX_POWER_W,
    latency_to_first_frame,
    per_latent_frame_flops,
    stream_requirement,
    streaming_levers,
)
from model.roofline import TOPS
from model.workload import build_video_dit


@pytest.fixture(scope="module")
def vid():
    return build_video_dit()


# --------------------------------------------------------------------------
# Frame rate conversions
# --------------------------------------------------------------------------

def test_pixel_fps_converts_to_latent_fps(vid):
    """30 display fps with 4x temporal compression = 7.5 network steps/s."""
    b = stream_requirement(vid, pixel_fps=30.0)
    assert b.latent_fps == pytest.approx(30.0 / vid.cfg.vae_temporal)
    assert b.latent_fps == pytest.approx(7.5)


def test_frame_budget_is_33ms_at_30fps(vid):
    b = stream_requirement(vid, pixel_fps=30.0)
    assert b.avg_frame_ms == pytest.approx(1000 / 30, rel=1e-6)
    assert 33 < b.avg_frame_ms < 34


def test_60fps_costs_twice_30fps(vid):
    a = stream_requirement(vid, pixel_fps=30.0)
    b = stream_requirement(vid, pixel_fps=60.0)
    assert b.effective_tops == pytest.approx(2 * a.effective_tops)


# --------------------------------------------------------------------------
# Step count is the dominant variable
# --------------------------------------------------------------------------

def test_cost_is_linear_in_steps(vid):
    a = per_latent_frame_flops(vid, steps=1)["total"]
    b = per_latent_frame_flops(vid, steps=4)["total"]
    assert b == pytest.approx(4 * a, rel=1e-9)


def test_fifty_steps_is_hopeless_at_30fps(vid):
    """~2.5 kW class: ~17x the power budget. Must fail loudly, not silently."""
    b = stream_requirement(vid, pixel_fps=30.0, steps=50)
    assert not b.within_power
    assert b.mac_power_w > 2000


def test_one_step_fits_the_power_budget(vid):
    """The only arithmetically viable configuration."""
    b = stream_requirement(vid, pixel_fps=30.0, steps=1)
    assert b.within_power, f"1-step needs {b.total_power_w:.0f} W"
    assert b.peak_tops < 2000


def test_two_steps_still_fits_but_four_does_not(vid):
    """The boundary is between 2 and 4 steps. With factorized temporal
    attention, 2-step streaming is inside a 150 W budget -- a materially better
    story than single-step-only, and worth keeping true."""
    two = stream_requirement(vid, pixel_fps=30.0, steps=2)
    four = stream_requirement(vid, pixel_fps=30.0, steps=4)
    assert two.within_power, f"2-step needs {two.total_power_w:.0f} W"
    assert not four.within_power, f"4-step should exceed budget, got {four.total_power_w:.0f} W"


# --------------------------------------------------------------------------
# Temporal attention must be bounded
# --------------------------------------------------------------------------

def test_temporal_attention_grows_with_window(vid):
    small = per_latent_frame_flops(vid, 1, temporal_window=2)["temporal_attn"]
    large = per_latent_frame_flops(vid, 1, temporal_window=8)["temporal_attn"]
    assert large == pytest.approx(4 * small, rel=1e-9)


def test_unbounded_history_would_not_converge(vid):
    """A window equal to the whole clip is the offline cost, not streaming.

    This is the check that catches a model that silently attends over all past
    frames and reports an impossible-but-plausible streaming number.
    """
    streaming = per_latent_frame_flops(vid, 1, temporal_window=8)["total"]
    offline = vid.per_video_flops() / vid.cfg.steps / vid.latent_frames
    assert streaming < offline


def test_attention_is_a_minority_at_480p_streaming(vid):
    p = per_latent_frame_flops(vid, 1, temporal_window=8)
    assert p["linear"] / p["total"] > 0.5


def test_linear_layers_dominate_per_frame(vid):
    p = per_latent_frame_flops(vid, 1, temporal_window=8)
    assert p["linear"] > 3 * (p["spatial_attn"] + p["temporal_attn"])


# --------------------------------------------------------------------------
# Throughput requirements
# --------------------------------------------------------------------------

def test_bandwidth_requirement_is_modest(vid):
    """Weights re-read 7.5x/s, not 30x/s: streaming is not a bandwidth problem."""
    b = stream_requirement(vid, pixel_fps=30.0, steps=1)
    assert b.bandwidth_gbs < 256, f"streaming needs {b.bandwidth_gbs:.0f} GB/s"


def test_power_matches_energy_accounting(vid):
    """Required MAC power must equal effective TOPS x 0.16 W/TOPS."""
    b = stream_requirement(vid, pixel_fps=30.0, steps=1)
    assert b.mac_power_w == pytest.approx(b.effective_tops * 0.16)
    assert b.total_power_w == pytest.approx(b.mac_power_w + 36.0)


def test_peak_tops_accounts_for_utilisation(vid):
    b = stream_requirement(vid, pixel_fps=30.0, steps=1, utilisation=0.30)
    assert b.peak_tops == pytest.approx(b.effective_tops / 0.30)


def test_lower_utilisation_needs_a_bigger_array(vid):
    eff = stream_requirement(vid, 30.0, 1, utilisation=0.50)
    slow = stream_requirement(vid, 30.0, 1, utilisation=0.20)
    assert slow.peak_tops > eff.peak_tops


# --------------------------------------------------------------------------
# First-frame latency
# --------------------------------------------------------------------------

def test_first_frame_is_sub_second_at_one_step(vid):
    r = latency_to_first_frame(vid, steps=1, throughput_tops=411.0)
    assert r["first_frame_s"] < 1.0


def test_first_frame_grows_with_steps(vid):
    a = latency_to_first_frame(vid, steps=1)["first_frame_s"]
    b = latency_to_first_frame(vid, steps=4)["first_frame_s"]
    assert b == pytest.approx(4 * (a - 0.05) + 0.05, rel=1e-6)


# --------------------------------------------------------------------------
# Levers
# --------------------------------------------------------------------------

def test_levers_are_ordered_sensibly(vid):
    rows = {r["name"]: r for r in streaming_levers(vid)}
    assert rows["1 step, temporal window 8"]["peak_tops"] < \
        rows["4 steps, window 8"]["peak_tops"]
    # smaller model is cheaper
    assert rows["1 step, smaller 6.5B"]["peak_tops"] < \
        rows["1 step, temporal window 8"]["peak_tops"]
    # 720p is much more expensive
    assert rows["1 step, 720p (2.1x tokens)"]["peak_tops"] > \
        rows["1 step, temporal window 8"]["peak_tops"]


def test_configs_that_fit_are_all_low_step(vid):
    """Whatever fits must be a <=2-step configuration; anything at 4+ steps
    exceeds the budget and is not a streaming option at 150 W."""
    fits = [r["name"] for r in streaming_levers(vid) if r["within_power"]]
    assert fits, "at least one configuration must fit, else the part cannot stream"
    for name in fits:
        assert ("1 step" in name) or ("2 steps" in name), \
            f"{name} fits but is a high-step config -- recheck the model"


def test_current_design_is_about_the_right_size_for_one_step(vid):
    """Sustaining 30 fps at 1 step needs ~1.0-1.5x the current 1372-TOPS array.

    If this ratio drifts far from 1, either the workload or the part changed and
    the 'marginal fit' story is no longer true.
    """
    b = stream_requirement(vid, 30.0, steps=1, utilisation=0.30)
    ratio = b.peak_tops / 1372.0
    assert 0.7 < ratio < 1.6, f"ratio {ratio:.2f} -- claim no longer holds"


# --------------------------------------------------------------------------
# Step-count frontier and hard physical limits (added for the 20-step target)
# --------------------------------------------------------------------------

def test_utilisation_default_is_gemm_not_decode():
    """Video frames are M=1560 GEMMs, not batch-1 GEMV. Using the 30% decode
    utilisation would double the array estimate and mislead the whole budget."""
    from model.streaming import stream_requirement as sr
    import inspect
    assert inspect.signature(sr).parameters["utilisation"].default == 0.60


def test_reticle_ceiling_is_a_hard_limit(vid):
    """N5 reticle ~858 mm^2 caps a single die at ~3,260 TOPS of fabric."""
    from model.streaming import RETICLE_MM2, max_single_die_tops
    ceiling = max_single_die_tops()
    assert RETICLE_MM2 == 858.0
    assert 2000 < ceiling < 4000


def test_twenty_steps_at_30fps_cannot_fit_one_die(vid):
    """The load-bearing negative result. 20-step 480p 30fps needs ~10.4k TOPS,
    ~3.2x the reticle ceiling and ~7x the power budget."""
    from model.streaming import reachable_at_steps
    r = reachable_at_steps(vid, steps=20, pixel_fps=30.0)
    assert not r["fits_one_die"]
    assert r["dies_needed"] >= 3
    assert not r["within_power"]
    assert 5 < r["power_shortfall_x"] < 10


def test_one_and_two_steps_fit_the_budget_and_one_die(vid):
    from model.streaming import reachable_at_steps
    for st in (1, 2):
        r = reachable_at_steps(vid, steps=st, pixel_fps=30.0)
        assert r["within_power"], f"{st} step needs {r['total_power_w']:.0f} W"
        assert r["fits_one_die"]


def test_step_frontier_is_monotonic(vid):
    from model.streaming import step_count_frontier
    rows = step_count_frontier(vid)
    tops = [r["peak_tops"] for r in rows]
    assert all(a < b for a, b in zip(tops, tops[1:]))


def test_more_steps_never_needs_fewer_dies(vid):
    from model.streaming import step_count_frontier
    dies = [r["dies_needed"] for r in step_count_frontier(vid)]
    assert all(a <= b for a, b in zip(dies, dies[1:]))


def test_reducing_resolution_buys_steps(vid):
    """The one lever that stays inside a single die: fewer tokens."""
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    large = stream_requirement(build_video_dit(width=832, height=480),
                               30, 20, utilisation=0.60, w_per_eff_tops=0.08)
    small = stream_requirement(build_video_dit(width=512, height=288),
                               30, 20, utilisation=0.60, w_per_eff_tops=0.08)
    assert small.effective_tops < 0.4 * large.effective_tops


def test_lower_fps_buys_steps_linearly(vid):
    """20 steps at 15 fps needs half the throughput of 20 steps at 30 fps."""
    from model.streaming import stream_requirement
    a = stream_requirement(vid, 30, 20, utilisation=0.60, w_per_eff_tops=0.08)
    b = stream_requirement(vid, 15, 20, utilisation=0.60, w_per_eff_tops=0.08)
    assert a.effective_tops == pytest.approx(2 * b.effective_tops)


def test_small_model_at_low_res_can_hit_20_steps_in_150w():
    """A 6.5B model at 512x288 makes 20 steps fit -- the only single-die path."""
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    m = build_video_dit(d_model=4096, depth=32, ffn_dim=11008,
                        width=512, height=288)
    b = stream_requirement(m, 30, 20, utilisation=0.60, w_per_eff_tops=0.08)
    assert b.within_power, f"needs {b.total_power_w:.0f} W"
    assert b.peak_tops < 3000   # fits one die


# --------------------------------------------------------------------------
# Resolution x steps x fps frontier (added for the 5/10/20-step question)
# --------------------------------------------------------------------------

def test_resolution_and_steps_trade_off_monotonically():
    """Higher resolution or more steps always costs more; no exception."""
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    for w, h in ((832, 480), (1024, 576), (1280, 720)):
        v = build_video_dit(width=w, height=h)
        prev = 0
        for st in (1, 5, 10, 20):
            p = stream_requirement(v, 30, st, utilisation=0.60,
                                   w_per_eff_tops=0.08).total_power_w
            assert p > prev
            prev = p


def test_max_steps_at_150w_14b():
    """14B model: 480p 4 steps, 576p 3 steps, 720p 1 step fit one die at 150 W."""
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    expect = {(832, 480): 4, (1024, 576): 3, (1280, 720): 1}
    for (w, h), want in expect.items():
        v = build_video_dit(width=w, height=h)
        best = 0
        for st in range(1, 25):
            b = stream_requirement(v, 30, st, utilisation=0.60, w_per_eff_tops=0.08)
            from model.streaming import max_single_die_tops
            if b.total_power_w <= 150 and b.peak_tops <= max_single_die_tops():
                best = st
        assert best == want, f"{w}x{h}: got {best}, expected {want}"


def test_480p_five_steps_is_marginal_not_impossible():
    """161 W vs 150 W: a 9% gap, closable by 27 fps or a slightly better array.
    This is the most useful single number in Part 3 -- do not let it drift."""
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    v = build_video_dit()
    b = stream_requirement(v, 30, 5, utilisation=0.60, w_per_eff_tops=0.08)
    assert 150 < b.total_power_w < 175, f"got {b.total_power_w:.0f} W"
    slow = stream_requirement(v, 27, 5, utilisation=0.60, w_per_eff_tops=0.08)
    assert slow.within_power


def test_utilisation_does_not_change_power_only_area():
    """The subtle one: power is work done, not array size. Raising utilisation
    shrinks the array you must buy but does not cut the thermal load."""
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    v = build_video_dit()
    lo = stream_requirement(v, 30, 5, utilisation=0.30, w_per_eff_tops=0.08)
    hi = stream_requirement(v, 30, 5, utilisation=0.70, w_per_eff_tops=0.08)
    assert lo.total_power_w == pytest.approx(hi.total_power_w)
    assert lo.peak_tops > 2 * hi.peak_tops


def test_fp8_doubles_power_and_breaks_480p_5steps():
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    v = build_video_dit()
    fp4 = stream_requirement(v, 30, 5, utilisation=0.60, w_per_eff_tops=0.08)
    fp8 = stream_requirement(v, 30, 5, utilisation=0.60, w_per_eff_tops=0.16)
    assert fp8.total_power_w > 1.7 * fp4.total_power_w
    assert not fp8.within_power


def test_small_model_buys_steps():
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    big = build_video_dit()
    small = build_video_dit(d_model=4096, depth=32, ffn_dim=11008)
    for st in (5, 10):
        a = stream_requirement(big, 30, st, utilisation=0.60, w_per_eff_tops=0.08)
        b = stream_requirement(small, 30, st, utilisation=0.60, w_per_eff_tops=0.08)
        assert b.total_power_w < 0.75 * a.total_power_w


def test_10_steps_needs_multiple_dies_at_every_resolution():
    from model.streaming import stream_requirement
    from model.workload import build_video_dit
    for w, h in ((832, 480), (1024, 576), (1280, 720)):
        v = build_video_dit(width=w, height=h)
        b = stream_requirement(v, 30, 10, utilisation=0.60, w_per_eff_tops=0.08)
        from model.streaming import max_single_die_tops
        dies = -(-int(b.peak_tops) // int(max_single_die_tops()))
        assert dies >= 2, f"{w}x{h} 10-step claimed {dies} die(s)"


def test_attention_share_grows_with_resolution():
    """At 720p spatial attention is ~10% of per-frame cost, not ~5%.
    Still not dominant, but no longer negligible."""
    from model.streaming import per_latent_frame_flops
    from model.workload import build_video_dit
    shares = []
    for w, h in ((832, 480), (1280, 720)):
        v = build_video_dit(width=w, height=h)
        p = per_latent_frame_flops(v, 1)
        shares.append((p["spatial_attn"] + p["temporal_attn"]) / p["total"])
    assert shares[1] > shares[0]
    assert shares[1] < 0.15   # still a minority


# --------------------------------------------------------------------------
# 300 W budget: area is MAC-driven, reticle binds before power
# --------------------------------------------------------------------------

def test_area_is_mac_limited_at_every_size():
    """The misconception killer: a bigger power budget never enlarges the die
    directly. The power-density cap stays far below the MAC-count floor."""
    from model.area_power import ChipConfig, area_estimate
    for tops in (1372, 2079, 3119, 3639):
        a = area_estimate(ChipConfig(peak_tops=tops))
        assert a.binding == "MAC count", f"{tops} TOPS bound by {a.binding}"
        assert a.fabric_power_cap_mm2 < 0.6 * a.fabric_floor_mm2


def test_reticle_ceiling_solved_from_area_model():
    from model.streaming import max_single_die_tops
    c = max_single_die_tops()
    assert 3400 < c < 3900, f"ceiling {c:.0f} TOPS unexpected"


def test_reticle_binds_before_power_at_300w():
    """At 480p/14B the step-7 array hits the 858 mm2 reticle while using only
    ~70% of a 300 W budget. Raising watts buys nothing past that point."""
    from model.area_power import ChipConfig, area_estimate
    from model.streaming import max_single_die_tops, stream_requirement
    from model.workload import build_video_dit
    v = build_video_dit()
    b = stream_requirement(v, 30, 7, utilisation=0.60, w_per_eff_tops=0.08)
    assert b.peak_tops > max_single_die_tops()
    assert b.total_power_w < 0.75 * 300, (
        f"expected reticle to bind first, got {b.total_power_w:.0f} W")


def test_300w_max_steps_one_die_14b():
    from model.streaming import max_single_die_tops, stream_requirement
    from model.workload import build_video_dit
    ceil = max_single_die_tops()
    expect = {(832, 480): 6, (1024, 576): 4, (1280, 720): 2}
    for (w, h), want in expect.items():
        v = build_video_dit(width=w, height=h)
        best = 0
        for st in range(1, 31):
            b = stream_requirement(v, 30, st, utilisation=0.60,
                                   w_per_eff_tops=0.08)
            if b.total_power_w <= 300 and b.peak_tops <= ceil:
                best = st
        assert best == want, f"{w}x{h}: got {best}, expected {want}"


def test_300w_doubles_step_count_vs_150w_at_480p():
    """150 W allows 4 steps; 300 W allows 6. A real gain, bought with area."""
    from model.streaming import max_single_die_tops, stream_requirement
    from model.workload import build_video_dit
    ceil = max_single_die_tops()
    v = build_video_dit()

    def max_steps(budget):
        best = 0
        for st in range(1, 31):
            b = stream_requirement(v, 30, st, utilisation=0.60,
                                   w_per_eff_tops=0.08)
            if b.total_power_w <= budget and b.peak_tops <= ceil:
                best = st
        return best

    assert max_steps(150) == 4
    assert max_steps(300) == 6


def test_twenty_steps_still_needs_multiple_dies_at_300w():
    """The headline: quadrupling power does not make 20 steps a single die."""
    from model.streaming import max_single_die_tops, stream_requirement
    from model.workload import build_video_dit
    b = stream_requirement(build_video_dit(), 30, 20, utilisation=0.60,
                           w_per_eff_tops=0.08)
    assert b.peak_tops > 2.5 * max_single_die_tops()


def test_small_model_buys_many_more_steps_at_300w():
    """6.5B at 720p reaches 5 steps where 14B manages 2."""
    from model.streaming import max_single_die_tops, stream_requirement
    from model.workload import build_video_dit
    ceil = max_single_die_tops()
    big = build_video_dit(width=1280, height=720)
    small = build_video_dit(width=1280, height=720, d_model=4096, depth=32,
                            ffn_dim=11008)

    def max_steps(v):
        best = 0
        for st in range(1, 31):
            b = stream_requirement(v, 30, st, utilisation=0.60,
                                   w_per_eff_tops=0.08)
            if b.total_power_w <= 300 and b.peak_tops <= ceil:
                best = st
        return best

    assert max_steps(small) > max_steps(big)
    assert max_steps(small) == 5
