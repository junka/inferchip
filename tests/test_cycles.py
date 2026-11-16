"""Tests for the cycle-level model.

The load-bearing claims:
  * utilisation is computed, not assumed, and lands in the 75-95% range for
    video streaming rather than the 60% placeholder in streaming.py;
  * edge waste depends on how the array count divides N, and can be 3x worse
    for a "nicer" array count (32 is not better than 20);
  * DRAM traffic per latent frame matches streaming.py (~48 GB/s), which
    independently validates both models;
  * output is written at activation precision, not accumulator precision;
  * the four loss categories are separated and sum to (1 - useful).
"""

import math
import pytest

from model.cycles import (
    ArrayConfig,
    TileConfig,
    model_layer,
    model_layers,
)
from model.workload import Layer, build_video_dit


@pytest.fixture(scope="module")
def vid_layers():
    v = build_video_dit()
    S = v.frame_tokens
    return v, [Layer(l.name, S, l.k, l.n) for l in v.layers()]


# --------------------------------------------------------------------------
# Basic accounting
# --------------------------------------------------------------------------

def test_single_array_cycle_count_is_exact_for_aligned_gemm():
    """M=N=K multiples of the array side and K-block: padding losses are zero.

    Compute cycles are still padded-execution + pipeline fill/drain: 2 m_tiles
    x 2 n_tiles = 4 tiles, each paying 2*128-1 = 255 cycles of fill/drain, plus
    the first-block fill each tile pays because the array cannot start until
    k-block 0 has landed (measured in RTL, see model_layer).
    """
    a = ArrayConfig(side=128, clock_ghz=1.5)
    t = TileConfig(k_block=256)
    r = model_layer("t", 256, 512, 256, a, t, n_arrays=1)
    assert r.cycles.edge_cycles == pytest.approx(0)
    assert r.cycles.k_tail_cycles == pytest.approx(0)
    # padded exec 2048 + pipeline 4*255 + first-block fill 4*256 (k_block/ways)
    # + output drain 4*128 (one row/cycle)
    assert r.cycles.compute_cycles == pytest.approx(
        2048 + 4 * 255 + 4 * 256 + 4 * 128)


def test_useful_macs_is_the_real_gemm_size():
    a, t = ArrayConfig(), TileConfig()
    r = model_layer("t", 100, 200, 300, a, t, n_arrays=1)
    assert r.cycles.useful_macs == 100 * 200 * 300


def test_compute_cycles_never_below_ideal():
    a, t = ArrayConfig(), TileConfig()
    r = model_layer("t", 100, 200, 300, a, t, n_arrays=1)
    ideal = 100 * 200 * 300 / (128 * 128)
    assert r.cycles.compute_cycles >= ideal


# --------------------------------------------------------------------------
# Loss categorisation
# --------------------------------------------------------------------------

def test_edge_loss_from_padding_m():
    """M=200 needs 2 tiles of 128; 56 rows of padding.

    Use a long K so the per-tile compute dwarfs the fixed pipeline fill --
    otherwise pipeline, not edge, correctly dominates for small tiles.
    """
    a, t = ArrayConfig(), TileConfig()
    r = model_layer("t", 200, 2048, 256, a, t, n_arrays=1)
    assert r.cycles.edge_cycles > 0
    assert r.cycles.dominant_loss(1, 128) == "edge"


def test_k_tail_loss_when_k_not_multiple_of_block():
    a = ArrayConfig()
    r = model_layer("t", 256, 300, 256, a, TileConfig(k_block=256), n_arrays=1)
    assert r.cycles.k_tail_cycles > 0


def test_no_k_tail_when_k_divides_evenly():
    a = ArrayConfig()
    r = model_layer("t", 256, 512, 256, a, TileConfig(k_block=256), n_arrays=1)
    assert r.cycles.k_tail_cycles == pytest.approx(0)


def test_sram_stall_when_feed_is_too_narrow():
    """512 B/cycle feeds 128 PEs x (1 + 1) bytes exactly. Halving it halves rate."""
    t = TileConfig(weight_bits=8, act_bits=8)
    # 128 PEs x (1 A byte + 1 B byte) = 256 B/cycle is the exact requirement.
    exact = ArrayConfig(sram_bytes_per_cycle=256)
    half = ArrayConfig(sram_bytes_per_cycle=128)
    r_e = model_layer("t", 512, 512, 512, exact, t, n_arrays=1)
    r_h = model_layer("t", 512, 512, 512, half, t, n_arrays=1)
    assert r_e.cycles.sram_stall_cycles == pytest.approx(0)
    assert r_h.cycles.sram_stall_cycles > 0
    # Half the feed doubles the padded execution; the stall is exactly the
    # padded-execution time, i.e. compute minus the fixed overheads that do not
    # scale with feed rate (pipeline fill, first-block fill, drain).
    padded = (r_e.cycles.compute_cycles
              - r_e.cycles.pipeline_stall_cycles
              - r_e.cycles.first_fill_cycles
              - r_e.cycles.output_drain_cycles)
    assert r_h.cycles.sram_stall_cycles == pytest.approx(padded)


def test_output_written_at_activation_precision_not_accumulator():
    """A 4-byte accumulator stays in the PEs; only the result is stored.
    Charging accum_bits inflates traffic ~4x and fakes a bandwidth wall."""
    a = ArrayConfig(activations_resident=False)
    t = TileConfig(act_bits=8, accum_bits=32)
    r = model_layer("t", 128, 128, 128, a, t, n_arrays=1)
    # a + b + c with all 1-byte and 128x128x128: 3 * 16384 bytes
    assert r.cycles.dram_bytes <= 3 * 128 * 128 + 1


def test_losses_are_bounded_and_disjoint():
    _, layers = None, None
    a, t = ArrayConfig(), TileConfig()
    r = model_layer("t", 200, 300, 200, a, t, n_arrays=1)
    ls = r.cycles.losses(1, 128)
    for k, v in ls.items():
        assert 0.0 <= v <= 1.0, f"{k}={v}"
    # The categories are disjoint and must partition all cycles exactly.
    assert sum(ls.values()) == pytest.approx(1.0, abs=1e-9)
    assert ls["useful"] == pytest.approx(r.utilisation)


def test_pipeline_fill_is_accounted():
    """Systolic fill/drain is exposed per tile: 2*side-1 cycles. For a single
    small tile it dominates, which is why short-K attention is inefficient."""
    a, t = ArrayConfig(), TileConfig()
    one_tile = model_layer("t", 128, 256, 128, a, t, n_arrays=1)
    assert one_tile.cycles.pipeline_stall_cycles == pytest.approx(2 * 128 - 1)
    ls = one_tile.cycles.losses(1, 128)
    assert "pipeline" in ls


# --------------------------------------------------------------------------
# Array-count scaling: the surprising part
# --------------------------------------------------------------------------

def test_more_arrays_increase_throughput(vid_layers):
    _, layers = vid_layers
    t = TileConfig(weight_bits=4, act_bits=8)
    small = model_layers(layers, ArrayConfig(), t, n_arrays=8)
    big = model_layers(layers, ArrayConfig(), t, n_arrays=32)
    assert big.total_seconds < small.total_seconds


def test_utilisation_is_computed_not_assumed(vid_layers):
    """The whole point: this replaces streaming.py's 60% placeholder with a
    number from tiling. It must land in a plausible band, not at 60 by luck."""
    _, layers = vid_layers
    r = model_layers(layers, ArrayConfig(),
                     TileConfig(weight_bits=4, act_bits=8), n_arrays=20)
    assert 0.75 < r.overall_utilisation <= 1.0, (
        f"computed utilisation {r.overall_utilisation:.2f}")


def test_edge_loss_depends_on_how_array_count_divides_n(vid_layers):
    """32 arrays is *not* better than 20: 5120/32=160 columns per array pads
    badly across 128-wide tiles, while 5120/20=256 divides cleanly."""
    _, layers = vid_layers
    t = TileConfig(weight_bits=4, act_bits=8)
    r20 = model_layers(layers, ArrayConfig(), t, n_arrays=20)
    r32 = model_layers(layers, ArrayConfig(), t, n_arrays=32)
    assert r20.aggregate_losses()["edge"] < r32.aggregate_losses()["edge"]


def test_dram_traffic_per_frame_matches_streaming_model(vid_layers):
    """Independent cross-check: cycles.py and streaming.py must agree on the
    per-frame weight traffic (~6.3 GB at fp4), or one of them is wrong."""
    v, layers = vid_layers
    r = model_layers(layers, ArrayConfig(),
                     TileConfig(weight_bits=4, act_bits=8), n_arrays=20)
    dram_gb = sum(x.cycles.dram_bytes for x in r.results) / 1e9
    weights_gb = v.params() * 0.5 / 1e9
    assert weights_gb * 0.9 < dram_gb < weights_gb * 1.5, (
        f"{dram_gb:.1f} GB vs {weights_gb:.1f} GB of weights")


def test_activation_spill_doubles_traffic(vid_layers):
    _, layers = vid_layers
    t = TileConfig(weight_bits=4, act_bits=8)
    res = model_layers(layers, ArrayConfig(activations_resident=True), t, n_arrays=20)
    spill = model_layers(layers, ArrayConfig(activations_resident=False), t, n_arrays=20)
    a = sum(x.cycles.dram_bytes for x in res.results)
    b = sum(x.cycles.dram_bytes for x in spill.results)
    assert b > a


# --------------------------------------------------------------------------
# Streaming budget check
# --------------------------------------------------------------------------

def test_one_latent_frame_fits_the_30fps_budget(vid_layers):
    """At 20 arrays a latent frame must compute in under 133 ms to sustain
    30 pixel fps with a 4x temporal VAE."""
    _, layers = vid_layers
    r = model_layers(layers, ArrayConfig(),
                     TileConfig(weight_bits=4, act_bits=8), n_arrays=20)
    budget_ms = 1000.0 / 7.5
    assert r.total_seconds * 1e3 < budget_ms, (
        f"{r.total_seconds*1e3:.1f} ms > {budget_ms:.1f} ms")


def test_array_count_changes_latency_meaningfully(vid_layers):
    """8 arrays is ~2.5x slower than 20 -- the array count is the latency knob."""
    _, layers = vid_layers
    t = TileConfig(weight_bits=4, act_bits=8)
    r8 = model_layers(layers, ArrayConfig(), t, n_arrays=8)
    r20 = model_layers(layers, ArrayConfig(), t, n_arrays=20)
    assert r8.total_seconds > 2.0 * r20.total_seconds


# --------------------------------------------------------------------------
# Precision effects
# --------------------------------------------------------------------------

def test_fp8_weights_double_weight_traffic(vid_layers):
    _, layers = vid_layers
    r4 = model_layers(layers, ArrayConfig(), TileConfig(weight_bits=4, act_bits=8), n_arrays=20)
    r8 = model_layers(layers, ArrayConfig(), TileConfig(weight_bits=8, act_bits=8), n_arrays=20)
    a = sum(x.cycles.dram_bytes for x in r4.results)
    b = sum(x.cycles.dram_bytes for x in r8.results)
    assert b > 1.5 * a


def test_weight_width_does_not_change_cycles_when_compute_bound(vid_layers):
    """At 8.2 TB/s the main GEMMs are compute-bound, so weight width is free in time.

    This test previously asserted that 8-bit weights were SLOWER than 4-bit,
    which was true when DRAM bound the model at 256 GB/s. Once
    `ArrayConfig.chip_dram_gbs` was corrected to the 8.2 TB/s design point the
    workload became compute-bound and the two became identical.

    That is the honest result, and it is worth pinning: narrowing weights buys
    AREA and ENERGY, not throughput, at this design point. Anyone quoting
    "4-bit is faster" from the old numbers is quoting a superseded model.
    """
    _, layers = vid_layers
    r4 = model_layers(layers, ArrayConfig(), TileConfig(weight_bits=4, act_bits=8), n_arrays=20)
    r8 = model_layers(layers, ArrayConfig(), TileConfig(weight_bits=8, act_bits=8), n_arrays=20)
    assert r8.total_seconds == pytest.approx(r4.total_seconds, rel=1e-9), (
        "weight width should not change cycles when compute-bound; if it does, "
        "DRAM has become the limit again and that is worth knowing")


# --------------------------------------------------------------------------
# Attention: the efficiency trap a FLOP model cannot see
# --------------------------------------------------------------------------

def test_attention_has_short_reduction_dim():
    """head_dim=128 < k_block=256 means half of every K-block is padding.
    A FLOP counter reports attention as cheap; the cycle model sees the waste."""
    from model.cycles import model_attention
    r = model_attention("attn", 1560, 5120, 40, 128, n_arrays=1)
    ls = r.cycles.losses(1, 128)
    assert ls["k_tail"] > 0.1, f"expected K-tail waste, got {ls['k_tail']:.2f}"


def test_attention_k_tail_shrinks_with_smaller_k_block():
    """Setting k_block=128 removes the head_dim padding entirely."""
    from model.cycles import model_attention
    big = model_attention("a", 1560, 5120, 40, 128,
                          tile=TileConfig(k_block=256), n_arrays=1)
    small = model_attention("a", 1560, 5120, 40, 128,
                            tile=TileConfig(k_block=128), n_arrays=1)
    assert small.cycles.losses(1, 128)["k_tail"] < \
        big.cycles.losses(1, 128)["k_tail"]


def test_attention_is_negligible_next_to_linear_layers(vid_layers):
    """For 480p streaming, attention is a few percent of the compute. This is
    the quantitative reason not to build a special attention unit for video."""
    from model.cycles import model_attention
    _, layers = vid_layers
    lin = model_layers(layers, ArrayConfig(),
                       TileConfig(weight_bits=4, act_bits=8), n_arrays=20)
    att = model_attention("a", layers[0].m, 5120, 40, 128, n_arrays=20)
    assert att.seconds < 0.15 * lin.total_seconds


def test_causal_attention_saves_less_than_half():
    """Triangular tiling keeps full diagonal tiles, so causality saves
    (n+1)/2n, not 1/2."""
    from model.cycles import model_attention
    full = model_attention("a", 1560, 5120, 40, 128, n_arrays=20)
    causal = model_attention("a", 1560, 5120, 40, 128, n_arrays=20, causal=True)
    ratio = causal.seconds / full.seconds
    assert 0.5 < ratio < 1.0


# --------------------------------------------------------------------------
# Stage-1 headline numbers
# --------------------------------------------------------------------------

def test_seven_arrays_is_the_30fps_threshold(vid_layers):
    """Minimum array count sustaining 30 pixel fps (133.3 ms/latent frame).

    Now includes the output drain (one row per cycle per tile), which costs
    ~2% at K=5120. The threshold is asserted as a band because drain and
    pipeline overheads shifted it slightly from the drain-free figure.
    """
    _, layers = vid_layers
    t = TileConfig(weight_bits=4, act_bits=8)
    budget_ms = 1000.0 / 7.5

    def fits(n):
        r = model_layers(layers, ArrayConfig(), t, n_arrays=n)
        return r.total_seconds * 1e3 < budget_ms

    # The crossing must be somewhere in 6..9 arrays; pin the band, not one point,
    # so a small overlay change does not silently invalidate the claim.
    assert not fits(6), "6 arrays should not sustain 30 fps"
    assert fits(9), "9 arrays should sustain 30 fps"
    threshold = next(n for n in range(6, 12) if fits(n))
    assert threshold in (7, 8), f"threshold moved to {threshold} arrays"


def test_twenty_arrays_gives_real_headroom(vid_layers):
    """20 arrays is ~3x faster than the 30fps requirement, leaving room for the
    attention work, the VAE, and imperfect kernels."""
    _, layers = vid_layers
    r = model_layers(layers, ArrayConfig(),
                     TileConfig(weight_bits=4, act_bits=8), n_arrays=20)
    assert r.total_seconds * 1e3 < (1000 / 7.5) / 2.5


# --------------------------------------------------------------------------
# Edge loss, cross-checked against RTL (sim/tb_edge.cpp, make edge-check)
# --------------------------------------------------------------------------

def test_edge_loss_is_zero_for_aligned_shapes():
    """M and N whole multiples of S: no padding, so no edge loss at all."""
    a, t = ArrayConfig(side=8), TileConfig(k_block=16)
    r = model_layer("t", 16, 32, 16, a, t, n_arrays=1)
    assert r.cycles.losses(1, 8)["edge"] == pytest.approx(0.0)


def test_edge_loss_grows_with_misalignment():
    """More padding relative to useful work means more edge loss."""
    a, t = ArrayConfig(side=8), TileConfig(k_block=16)
    aligned = model_layer("t", 16, 32, 16, a, t, n_arrays=1)
    bad = model_layer("t", 17, 32, 17, a, t, n_arrays=1)
    assert (bad.cycles.losses(1, 8)["edge"]
            > aligned.cycles.losses(1, 8)["edge"])


def test_edge_worst_case_is_just_over_half():
    """With M = N = S+1, padding is nearly 2x the useful area -- edge loss is
    at its maximum for a single tile in each dimension."""
    a, t = ArrayConfig(side=8), TileConfig(k_block=16)
    r = model_layer("t", 9, 32, 9, a, t, n_arrays=1)
    mt = nt = 2
    padded = (mt * 8) * (nt * 8)
    useful = 9 * 9
    assert (padded - useful) / padded > 0.5


def test_array_count_changes_edge_loss():
    """The reason 20 arrays beat 32: N/array divides more cleanly."""
    def edge_for(n_arrays):
        r = model_layer("t", 1560, 5120, 15360,
                        ArrayConfig(side=128), TileConfig(k_block=256),
                        n_arrays=n_arrays)
        return r.cycles.losses(n_arrays, 128)["edge"]

    assert edge_for(20) < edge_for(32), (
        "20 arrays should pad N more cleanly than 32")


def test_edge_loss_in_twenty_arrays_is_small():
    """0.9% of padded N for the real layer shapes at 20 arrays."""
    r = model_layer("t", 1560, 5120, 15360, ArrayConfig(side=128),
                    TileConfig(k_block=256), n_arrays=20)
    assert r.cycles.losses(20, 128)["edge"] < 0.10


# --------------------------------------------------------------------------
# Load/compute overlap: the buffer-depth model
# --------------------------------------------------------------------------

def test_total_never_beats_dram_transfer_time():
    """A layer cannot finish before its bytes arrive, at any buffer depth.

    This was a real bug. The old form computed
        overlap = compute * (stages - 1)
    and subtracted it from DRAM time, so at stages=3 a layer "finished" in
    429k cycles while DRAM still needed 461k to deliver its operands. Buffering
    hides latency; it does not manufacture bandwidth.
    """
    args = ("t", 1560, 5120, 15360)
    base = model_layer(*args, ArrayConfig(side=128, buffer_stages=1),
                       TileConfig(k_block=256), n_arrays=20).cycles
    dram_only = base.total_cycles - base.compute_cycles
    for stages in (1, 2, 3, 4, 8):
        c = model_layer(*args, ArrayConfig(side=128, buffer_stages=stages),
                        TileConfig(k_block=256), n_arrays=20).cycles
        assert c.total_cycles >= dram_only - 1, (
            f"stages={stages}: total {c.total_cycles:.0f} < DRAM time "
            f"{dram_only:.0f}")
        assert c.total_cycles >= c.compute_cycles - 1


def test_one_buffer_exposes_all_dram_time():
    """With a single buffer nothing overlaps: total = compute + dram."""
    args = ("t", 1560, 5120, 15360)
    one = model_layer(*args, ArrayConfig(side=128, buffer_stages=1),
                      TileConfig(k_block=256), n_arrays=20).cycles
    two = model_layer(*args, ArrayConfig(side=128, buffer_stages=2),
                      TileConfig(k_block=256), n_arrays=20).cycles
    assert one.total_cycles > two.total_cycles
    assert one.dram_stall_cycles == pytest.approx(
        one.total_cycles - one.compute_cycles)


def test_more_stages_never_hurt():
    """Adding buffer depth must be monotonically non-worsening."""
    args = ("t", 1560, 5120, 15360)
    totals = [model_layer(*args, ArrayConfig(side=128, buffer_stages=s),
                          TileConfig(k_block=256), n_arrays=20
                          ).cycles.total_cycles for s in (1, 2, 3, 4)]
    for a, b in zip(totals, totals[1:]):
        assert b <= a + 1e-9, f"totals not monotonic: {totals}"


def test_deep_buffering_bottoms_out_at_the_critical_path():
    """Two stages is enough when DRAM dominates; deeper buys nothing."""
    args = ("t", 1560, 5120, 15360)
    two = model_layer(*args, ArrayConfig(side=128, buffer_stages=2),
                      TileConfig(k_block=256), n_arrays=20).cycles
    eight = model_layer(*args, ArrayConfig(side=128, buffer_stages=8),
                        TileConfig(k_block=256), n_arrays=20).cycles
    assert eight.total_cycles == pytest.approx(two.total_cycles, rel=1e-6)


# --------------------------------------------------------------------------
# SRAM bandwidth: a continuous rate, matching rtl/sram_port.sv
# --------------------------------------------------------------------------

def test_sram_ratio_is_one_when_port_is_wide_enough():
    """Port >= demand: no stall, matching the DEMAND<=PORT RTL configurations.

    DEMAND = array.side * (act_bytes + weight_bytes), i.e. the array's own
    consumption -- 128 * 2 = 256 B/cycle for the default INT8 config.
    """
    a = ArrayConfig(sram_bytes_per_cycle=256)
    t = TileConfig(weight_bits=8, act_bits=8)
    r = model_layer("t", 8, 32, 8, a, t, n_arrays=1)
    assert r.cycles.sram_stall_cycles == 0


def test_sram_stall_uses_the_fractional_ratio():
    """Demand 256, port 170: a step costs 1.506 clocks on average, not 2.

    The port delivers PORT_BYTES every clock without interruption, so credit
    carries across steps. `make sram-check` measures exactly this: at 96/64
    (ratio 1.5) 31 steps take 46 clocks, and a ceil() model would predict 62.
    """
    a = ArrayConfig(sram_bytes_per_cycle=170)
    t = TileConfig(weight_bits=8, act_bits=8)
    r = model_layer("t", 8, 32, 8, a, t, n_arrays=1)
    padded = (r.cycles.compute_cycles
              - r.cycles.pipeline_stall_cycles
              - r.cycles.first_fill_cycles
              - r.cycles.output_drain_cycles
              - r.cycles.sram_stall_cycles)
    expected = padded * (256 / 170 - 1.0)
    assert r.cycles.sram_stall_cycles == pytest.approx(expected, rel=1e-6)


def test_narrow_port_never_underestimates_stall():
    """A port just barely too narrow must still cost *something*."""
    wide = model_layer("t", 8, 32, 8, ArrayConfig(sram_bytes_per_cycle=256),
                       TileConfig(weight_bits=8, act_bits=8), 1)
    just_narrow = model_layer("t", 8, 32, 8,
                              ArrayConfig(sram_bytes_per_cycle=255),
                              TileConfig(weight_bits=8, act_bits=8), 1)
    assert wide.cycles.sram_stall_cycles == 0
    assert just_narrow.cycles.sram_stall_cycles > 0, (
        "256/255 is a real (if tiny) shortfall; it must not round down to zero")


# ---------------------------------------------------------------------------
# The GEMV K-split: it shortens the consume side only
# ---------------------------------------------------------------------------

def test_k_split_needs_a_load_port_at_least_as_wide():
    """R > LD_WAYS is load-bound, so the split buys nothing.

    The array consumes a k-block in K_BLOCK/R cycles but the loader still needs
    K_BLOCK/LD_WAYS to fill one. Charging only the division would report a
    saving the hardware cannot reach.

    Measured in RTL (S=8, K_BLOCK=32, N_KB=3): R=2 at LD_WAYS=1 gave 130 cycles
    with starve=31 against 147 at R=1 -- nearly no gain, and the starve count
    says why. At LD_WAYS=2 the same reduction took 83 cycles with starve=0.
    """
    a = ArrayConfig(side=128)
    narrow = TileConfig(k_block=256, load_ways=1)
    wide = TileConfig(k_block=256, load_ways=2)
    r1 = model_layer("g", 1, 5120, 4096, a, narrow, 28, r_split=1)
    r2n = model_layer("g", 1, 5120, 4096, a, narrow, 28, r_split=2)
    r2w = model_layer("g", 1, 5120, 4096, a, wide, 28, r_split=2)

    assert r2n.cycles.compute_cycles == pytest.approx(
        r1.cycles.compute_cycles, rel=1e-9), (
        "R=2 with a narrow load port must gain nothing: the fill side is the "
        "limit, not the compute side")
    assert r2w.cycles.compute_cycles < r1.cycles.compute_cycles * 0.75, (
        "a wide enough port must actually deliver the split's saving")


def test_k_split_is_capped_by_the_load_width():
    """Beyond the port width, more rows buy nothing until the port widens."""
    a = ArrayConfig(side=128)
    t2 = TileConfig(k_block=256, load_ways=2)
    r2 = model_layer("g", 1, 5120, 4096, a, t2, 28, r_split=2)
    r4 = model_layer("g", 1, 5120, 4096, a, t2, 28, r_split=4)
    assert r4.cycles.compute_cycles == pytest.approx(
        r2.cycles.compute_cycles, rel=1e-9), (
        "R=4 on a 2-wide port is still fill-limited, so it cannot beat R=2")
