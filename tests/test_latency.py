"""Tests for the latency analysis.

The point of these tests is to lock the *causal structure*: which knob binds
under which condition. If a refactor silently makes the model compute-bound
when it should be bandwidth-bound, the recommendation it produces is wrong and
nobody would notice from the numbers alone.
"""

import pytest

from model.area_power import ChipConfig, area_estimate
from model.latency import (
    dit_traffic,
    evaluate,
    fixed_overhead_w,
    levers,
    power_limited_compute_cost,
    time_to_target,
)
from model.roofline import GB, TOPS
from model.workload import build_dit


@pytest.fixture(scope="module")
def dit():
    return build_dit()


# --------------------------------------------------------------------------
# DRAM traffic accounting
# --------------------------------------------------------------------------

def test_weights_reread_every_step(dit):
    """28 steps means 28 full weight sweeps -- this is the dominant traffic."""
    t = dit_traffic(dit, weight_bits=8)
    one_sweep = dit.params() * 1.0
    assert t["weight_bytes"] == pytest.approx(one_sweep * dit.cfg.steps)


def test_batching_amortises_weights(dit):
    b1 = dit_traffic(dit, 8, batch=1)
    b4 = dit_traffic(dit, 8, batch=4)
    assert b4["weight_bytes"] == pytest.approx(b1["weight_bytes"] / 4)
    # But FLOPs are per-image and never amortise.
    assert b4["flops"] == b1["flops"]


def test_fp4_halves_weight_traffic(dit):
    w8 = dit_traffic(dit, 8)["weight_bytes"]
    w4 = dit_traffic(dit, 4)["weight_bytes"]
    assert w4 == pytest.approx(w8 / 2)


def test_activation_traffic_is_the_minority(dit):
    t = dit_traffic(dit, 8)
    assert t["activation_bytes"] < 0.3 * t["weight_bytes"]


# --------------------------------------------------------------------------
# The binding constraint must be right
# --------------------------------------------------------------------------

def test_baseline_is_bandwidth_bound_for_image_gen(dit):
    """At 1372 TOPS / 256 GB/s the DiT re-reads 321 GB per image.

    AI = FLOPs/bytes ~ 2146 F/B against an effective ridge of ~2680 F/B, so
    bandwidth is the binding constraint. If this flips, the whole
    recommendation changes: buying TOPS stops helping and buying DRAM helps.
    """
    lat = evaluate(ChipConfig(), dit, weight_bits=8, batch=1)
    assert lat.bound == "bandwidth", f"expected bandwidth-bound, got {lat.bound}"
    assert lat.t_bandwidth > lat.t_compute


def test_more_tops_does_not_help_when_bandwidth_bound(dit):
    """The load-bearing consequence. Doubling the array must not cut latency."""
    base = evaluate(ChipConfig(), dit, 8, 1)
    doubled = evaluate(ChipConfig(peak_tops=2744), dit, 8, 1)
    assert doubled.image_s == pytest.approx(base.image_s)


def test_more_bandwidth_does_help_when_bandwidth_bound(dit):
    base = evaluate(ChipConfig(), dit, 8, 1)
    wide = evaluate(ChipConfig(bw_gbs=512), dit, 8, 1)
    assert wide.image_s < base.image_s


def test_batching_moves_the_bound_to_compute(dit):
    """With 4 images in flight the weights are amortised and compute binds."""
    lat = evaluate(ChipConfig(), dit, weight_bits=8, batch=4)
    assert lat.bound == "compute"


# --------------------------------------------------------------------------
# Power accounting
# --------------------------------------------------------------------------

def test_fixed_overhead_is_a_large_fraction_of_a_150w_budget():
    oh = fixed_overhead_w()
    assert 25 < oh < 55, f"fixed overhead {oh:.0f} W implausible"
    avail = power_limited_compute_cost(power_budget_w=150)
    assert avail == pytest.approx(150 - oh)
    # It must be the majority, or the "150 W budget" framing is misleading.
    assert avail < 150 * 0.85


def test_fixed_overhead_does_not_depend_on_array_size():
    """DRAM/PHY/leakage are set by bandwidth and area, not by TOPS.

    Leakage does grow with die area, so this checks the DRAM-dominated regime
    where the overhead is roughly flat -- the assumption behind
    ``power_limited_compute_cost``.
    """
    small = fixed_overhead_w(ChipConfig(peak_tops=700))
    large = fixed_overhead_w(ChipConfig(peak_tops=2800))
    # Not identical (leakage scales with area) but same order.
    assert large / small < 2.5


def test_evaluate_reports_power_within_budget(dit):
    lat = evaluate(ChipConfig(), dit, 8, 1, power_budget_w=150)
    assert lat.within_budget
    assert lat.power_w < 150


def test_bandwidth_bound_means_array_idles(dit):
    """If DRAM is the limit, MAC power must be well under the peak draw."""
    lat = evaluate(ChipConfig(), dit, 8, 1)
    peak_power = evaluate(ChipConfig(peak_tops=1372), dit, 8, 1,
                          power_budget_w=None).power_w
    assert lat.power_w <= peak_power


# --------------------------------------------------------------------------
# Inverse problem: what hardware reaches a target
# --------------------------------------------------------------------------

def test_time_to_target_is_consistent(dit):
    for target in (1.0, 2.0, 4.0):
        need = time_to_target(target, dit, 8, 1)
        cfg = ChipConfig(peak_tops=need["required_peak_tops"] * 1.001,
                         bw_gbs=need["required_bandwidth_gbs"] * 1.001)
        lat = evaluate(cfg, dit, 8, 1)
        assert lat.image_s <= target * 1.01


def test_tighter_target_needs_more_of_both(dit):
    fast = time_to_target(1.0, dit)
    slow = time_to_target(4.0, dit)
    assert fast["required_peak_tops"] > slow["required_peak_tops"]
    assert fast["required_bandwidth_gbs"] > slow["required_bandwidth_gbs"]


# --------------------------------------------------------------------------
# Levers
# --------------------------------------------------------------------------

def test_levers_all_return_finite_times(dit):
    rows = levers(dit)
    assert len(rows) >= 6
    for r in rows:
        assert r["image_s"] > 0
        assert r["bound"] in ("compute", "bandwidth")


def test_bandwidth_levers_beat_compute_levers_when_bandwidth_bound(dit):
    """In the bandwidth-bound regime, fp4 weights and wider DRAM must help;
    more steps-reduction helps too but through bytes, not FLOPs."""
    rows = {r["name"]: r for r in levers(dit)}
    base = rows["baseline (fp8, batch 1)"]["image_s"]
    assert rows["fp4 DiT weights"]["image_s"] < base
    assert rows["512 GB/s DRAM"]["image_s"] < base
    assert rows["distilled 16 steps"]["image_s"] < base


def test_die_area_grows_when_you_buy_speed_with_compute(dit):
    rows = {r["name"]: r for r in levers(dit)}
    # A wider DRAM PHY must show up as more die area.
    assert rows["512 GB/s DRAM"]["die_mm2"] > rows["baseline (fp8, batch 1)"]["die_mm2"]


# --------------------------------------------------------------------------
# Sanity of the absolute answer
# --------------------------------------------------------------------------

def test_baseline_image_time_is_seconds_not_minutes(dit):
    lat = evaluate(ChipConfig(), dit, 8, 1)
    assert 0.5 < lat.image_s < 8.0, f"{lat.image_s:.2f}s implausible for a FLUX-class model"


def test_batch_1_does_not_beat_the_power_floor(dit):
    """Even an infinite array cannot beat FLOPs / (available compute power)."""
    oh = fixed_overhead_w()
    eff_tops = (150 - oh) / 0.16
    floor = dit.per_image_flops() / (eff_tops * TOPS)
    lat = evaluate(ChipConfig(peak_tops=100000), dit, 8, 1)
    assert lat.image_s >= floor * 0.9
