"""Tests for the quantised-GEMM accuracy chain.

The design point's case for 4-bit is a bandwidth argument; this module is the
arithmetic half. Three things to pin, and the second is the one that could
invalidate the whole path:

  1. the chain is wired correctly -- quantise, multiply, compare
  2. FP4 loses roughly 6x the relative error of FP8, not 2x and not 100x
  3. the E8M0 shared exponent costs something real over an exact block scale

None of these is a claim about model quality. A per-layer GEMM error is not a
network error; see the module docstring.
"""

from __future__ import annotations

import numpy as np
import pytest

from model.accuracy import (
    compare_schemes,
    gemm_error,
    layer_propagation,
    quant_scheme,
    rescale_cost,
)
from model.precision import FP4_E2M1, FP8_E4M3, FP16


def test_quantiser_reproduces_the_e2m1_grid():
    """Sanity: FP4 e2m1 has 8 magnitudes and the chain must land on them."""
    x = np.array([[1.0, 2.0, 0.3, -0.7, 5.9, 0.02]])
    q = quant_scheme(x, FP4_E2M1, "block", block=8)
    # Every dequantised value must be (code * block_scale).
    scale = q.ravel()[0] / 1.0  # first element quantises to 1.0 grid step
    assert scale > 0
    ratios = np.abs(q.ravel()) / scale
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    for r in ratios:
        assert np.min(np.abs(grid - r)) < 0.25, (
            f"{r:.3f} is not near an e2m1 code")


def test_a_wide_format_reproduces_the_reference_exactly():
    """The wiring check: quantise, multiply, dequantise, compare.

    Uses FP16 rather than FP8 on purpose. FP8 e4m3 has 3 mantissa bits, and
    block scaling maps `amax` to `max_finite` (448), so small elements in a
    block with a large maximum are pushed up the exponent range and lose
    precision -- correct behaviour, but it makes FP8 a poor wiring test.

    FP16 has 10 mantissa bits, so even after block scaling pushes the values
    into a high binade the error is bounded at ~2^-10 of the block maximum.
    The tolerance below is that bound, not a fitted number: 1e-3 is a little
    over 2^-10 = 9.8e-4, and the measured value is 9.3e-5 because most of the
    products land on smaller powers of two.
    """
    a = np.arange(1, 9, dtype=float).reshape(2, 4)
    b = np.arange(1, 9, dtype=float).reshape(4, 2)
    r = gemm_error(a, b, FP16, FP16, "block", 4)
    assert r.rel_error < 1e-3, (
        f"integer GEMM drifted to {r.rel_error:.2e}; that is worse than "
        f"FP16's 2^-10 mantissa bound, so the scale/reshape path is suspect")
    assert r.cosine == pytest.approx(1.0, abs=1e-6)


def test_block_scaling_is_not_exact_even_at_wide_formats_for_small_values():
    """A property worth pinning: block scaling trades small-value precision.

    The scale is `amax / max_finite`, so the LARGEST element in a block uses
    the full representable range and every other element is divided by a
    scale set by that maximum. In FP8 e4m3 with `amax=8`, the value 1 lands at
    56 in the scaled domain where the mantissa step is 4 -- so 1 is not
    exactly representable even though 1 is an integer FP8 can hold.

    That is the mechanism block scaling buys range with, and it is why outlier
    handling matters more than the nominal format width.
    """
    a = np.arange(1, 9, dtype=float).reshape(2, 4)
    b = np.arange(1, 9, dtype=float).reshape(4, 2)
    r = gemm_error(a, b, FP8_E4M3, FP8_E4M3, "block", 4)
    assert r.rel_error > 1e-6, (
        "FP8 block-scaled on amax=8 should NOT be exact; if it is, the "
        "scaling is not being applied")
    assert r.rel_error < 0.1, (
        f"{r.rel_error:.3f} is too large for a 3-mantissa-bit format")


def test_fp4_costs_about_six_times_the_error_of_fp8():
    """The quantitative claim, pinned so a regression cannot move it silently.

    On outlier-bearing weights, FP4's relative error is ~6x FP8's. The bounds
    are wide on purpose -- this asserts the ORDER OF MAGNITUDE, not a fitted
    constant, because the exact ratio depends on the random draw.
    """
    rows = {r.name: r for r in compare_schemes()}
    fp8 = rows["fp8 e4m3, block 32"]
    fp4 = rows["fp4 e2m1, block 32"]
    ratio = fp4.rel_error / fp8.rel_error
    assert 2.0 < ratio < 20.0, (
        f"FP4/FP8 error ratio is {ratio:.1f}x; the published expectation for "
        f"this shape is ~6x, so either the chain or the data changed")


def test_finer_blocks_beat_coarser_blocks():
    """Block 16 must beat block 32 on outlier-bearing data.

    Outliers set a block's scale, so a block that contains one is coarse for
    every other element in it. Halving the block halves how many elements pay
    for each outlier. If this does not hold, the block scaling is not doing
    what it claims.
    """
    by_name = {r.name: r for r in compare_schemes()}
    b16 = by_name["fp4 e2m1, block 16"]
    b32 = by_name["fp4 e2m1, block 32"]
    assert b16.rel_error < b32.rel_error, (
        f"block 16 ({b16.rel_error:.3e}) did not beat block 32 "
        f"({b32.rel_error:.3e}); block scaling may not be applied")


def test_e8m0_scale_costs_more_than_an_exact_scale():
    """MXFP4's shared power-of-two exponent is not free.

    An exact block scale is the quality upper bound; a power-of-two scale can
    only be right at the top of a binade, so it is always somewhat too coarse.
    The difference is small but real and must have the right sign.
    """
    rows = {r.name: r for r in compare_schemes()}
    exact = rows["fp4 e2m1, block 32"]
    mx = rows["fp4 e2m1, block 32, E8M0 (MXFP4)"]
    assert mx.rel_error > exact.rel_error, (
        "a power-of-two scale should never beat an exact one")


def test_per_channel_is_worse_than_block_scaling_on_outliers():
    """One scale per output column is coarser than one per 32 elements.

    This is why microscopy (block scaling) replaced per-channel in the
    literature, and it is a check that the two schemes are actually distinct
    code paths rather than the same one under two names.
    """
    rows = {r.name: r for r in compare_schemes()}
    ch = rows["fp4 e2m1, per-channel"]
    blk = rows["fp4 e2m1, block 32"]
    assert ch.rel_error > blk.rel_error, (
        "per-channel should be coarser than block-32 on outlier data")


def test_propagation_grows_with_layers_but_below_the_independent_bound():
    """A per-block error does NOT reach the output unchanged, and does not
    compound as sqrt(n)*eps either.

    Both halves matter. If the output error equalled the per-layer error, the
    residual path would be absorbing nothing and the stack would be one block
    deep. If it hit sqrt(n)*eps, every block's error would be arriving intact
    and the per-layer number would be the wrong thing to optimise.

    The real stack sits below the independent bound because most of `h` is the
    identity path, which no GEMM quantises.
    """
    p = layer_propagation(per_layer=0.0117, n_layers=48, d=64, seeds=4)
    assert p.measured > p.per_layer * 1.5, (
        f"output {p.measured:.2%} is barely above one block's "
        f"{p.per_layer:.2%}; errors are not accumulating at all")
    assert p.measured < p.independent * 0.9, (
        f"output {p.measured:.2%} is at or above sqrt(n)*eps "
        f"= {p.independent:.2%}; the residual dilution is not happening, so "
        f"the per-layer figure would be optimistic rather than conservative")


def test_larger_block_updates_push_the_error_toward_the_independent_bound():
    """`update_scale` is the assumption the propagation result rests on.

    A block that rewrites a larger fraction of the stream exposes more of the
    stream to quantisation, so the output error rises toward sqrt(n)*eps. This
    test exists so that assumption is visible: if someone changes the model to
    assume bigger updates, this fails rather than silently reporting a better
    number.
    """
    small = layer_propagation(per_layer=0.0117, n_layers=48,
                              update_scale=0.05, d=64, seeds=4)
    large = layer_propagation(per_layer=0.0117, n_layers=48,
                              update_scale=1.0, d=64, seeds=4)
    assert large.measured > small.measured * 2.0, (
        f"update_scale 1.0 gave {large.measured:.2%} and 0.05 gave "
        f"{small.measured:.2%}; a bigger block update must expose more error")
    assert large.measured < large.independent * 1.5, (
        f"{large.measured:.2%} exceeds even the independent bound by a wide "
        f"margin; the injection or the scaling is wrong")


def test_fp4_beats_int4_at_the_same_bit_width_on_outliers():
    """The int4-vs-FP4 decision, measured rather than argued.

    Both store 4 bits. e2m1's grid is dense near zero ([0,.5,1,1.5,2,3,4,6]);
    int4's is uniform over [-7,7]. On outlier-bearing weights most values are
    small, so the dense end is where codes get spent -- and FP4's error is
    measurably lower.

    The margin is modest (~12%), not the 2x that a mantissa-count argument
    would suggest, because int4 has no exponent and therefore no way to spend
    its codes unevenly. That is the trade: FP4 needs a decoder, int4 needs a
    wider accumulator, and on this data the decoder buys 12% accuracy.
    """
    rows = {r.name: r for r in compare_schemes()}
    i4 = rows["int4 symmetric, block 32"]
    f4 = rows["fp4 e2m1, block 32"]

    assert i4.bits == f4.bits == 4.0, "the comparison must be at equal width"
    assert f4.rel_error < i4.rel_error, (
        f"int4 ({i4.rel_error:.3e}) beat fp4 ({f4.rel_error:.3e}) on outlier "
        f"data; either the quantiser or the ranking claim changed")

    ratio = i4.rel_error / f4.rel_error
    assert ratio < 1.5, (
        f"int4 is {ratio:.2f}x worse than fp4; the module claims ~12%, so a "
        f"gap this large means one of the two grids is being applied wrong")


def test_mixed_int4_int8_costs_two_bits_for_three_percent():
    """int4 weights + int8 activations is a bad trade, and the numbers say so.

    The mixed shape is the intuitive compromise: spend the extra bits where
    the quantisation is harder. It does not work here. At 6 bits it lands
    within 3% of all-FP4 at 4 bits -- so two bits of storage buy almost
    nothing, because int4 weights are the binding term and 8-bit activations
    do not touch it.

    The assertion is two-sided on purpose. A one-sided "mixed is worse" would
    have been wrong: mixed is 3% BETTER. The claim worth pinning is that the
    improvement is negligible against a 50% storage increase.
    """
    rows = {r.name: r for r in compare_schemes()}
    mixed = rows["int4 weights + int8 acts, block 32"]
    all4 = rows["fp4 e2m1, block 32"]
    i8 = rows["int8 symmetric, block 32"]

    assert mixed.bits == 6.0, "the mixed shape should average 6 bits"
    assert abs(mixed.rel_error - all4.rel_error) / all4.rel_error < 0.10, (
        f"mixed ({mixed.rel_error:.3e}) and all-fp4 ({all4.rel_error:.3e}) "
        f"differ by more than 10%; the 'two bits buy nothing' claim rests on "
        f"them being close")
    assert mixed.rel_error > i8.rel_error * 5, (
        f"mixed is only {mixed.rel_error / i8.rel_error:.1f}x worse than int8; "
        f"the module claims ~12x")


def test_rescale_order_is_free_but_truncation_is_not():
    """The block scale's cost is truncation, not the order of accumulation.

    This pins both halves, because they lead to opposite conclusions:

      * if ORDER mattered, the design would need one accumulator per block
        (2560 bits/PE -- 5 MB at S=128, not buildable)
      * if only TRUNCATION matters, the accumulator just needs enough
        fractional bits, which is a number you can specify

    `frac_bits=16` must be indistinguishable from an exact-scale sum, and
    `frac_bits=0` must not be. The gap between them is the whole question.
    """
    rows = {fb: (extra, tot) for fb, extra, tot in rescale_cost()}
    assert 16 in rows and 0 in rows, "rescale_cost lost its endpoints"

    extra16, _ = rows[16]
    extra0, _ = rows[0]
    assert extra16 < 1e-5, (
        f"at 16 fractional bits the rescale still costs {extra16:.2e}; the "
        f"order of accumulation is not free after all, which would revive the "
        f"one-accumulator-per-block problem")
    assert extra0 > 1e-2, (
        f"at 0 fractional bits the rescale costs only {extra0:.2e}; integer "
        f"accumulation would be fine and the truncation concern was imaginary")
    assert extra0 / extra16 > 100, (
        "the truncation cost must span orders of magnitude, not a constant")


def test_rescale_truncation_error_falls_with_fractional_bits():
    """Monotone: more fractional bits can only help. Guards a coding slip.

    If a row were out of order the table would look plausible in isolation and
    the recommendation built on it would be wrong.
    """
    rows = rescale_cost(frac_bits=(0, 2, 4, 8, 12, 16))
    extras = [e for _, e, _ in rows]
    assert extras == sorted(extras, reverse=True), (
        f"truncation error is not monotone in fractional bits: {extras}")


def test_scale_channel_prices_three_distinct_options():
    """The exponent channel model must keep its three options separable.

    The point of this model is that "wide" and "hold" are the SAME hardware
    with different switching, while "shared" is genuinely different. If a
    refactor ever collapsed wide and hold into one row, the model would stop
    answering the question it was written for -- and the answer would look
    unchanged, which is why this is pinned.
    """
    from model.fp4_scale_channel import analyse

    r = analyse(side=128)
    by = {c.name: c for c in r["channels"]}

    assert set(by) == {"wide", "shared", "hold"}

    # wide and hold are the same wires and the same area
    assert by["wide"].wire_bytes == by["hold"].wire_bytes
    assert by["wide"].area_kb == by["hold"].area_kb
    # ... and both differ from shared in exactly the wire
    assert by["shared"].wire_bytes < by["wide"].wire_bytes

    # A full exponent side-band is 2x the codes it scales, so data+exponents
    # is 3x data. That ratio is the whole argument for `shared`.
    assert r["exp_bytes"] == 2.0 * r["data_bytes"]
    assert abs(by["wide"].wire_bytes / r["data_bytes"] - 3.0) < 1e-9

    # `shared` steals exp_bits/code_bits steps per block -- TWO at FP4, not one.
    # The first version of this model said one and understated the cost 2x; this
    # assertion is what would have caught it.
    assert abs(r["stolen_steps"] - r["exp_bits"] / r["code_bits"]) < 1e-12
    assert r["stolen_steps"] == 2.0
    assert abs(by["shared"].overhead - 2.0 / 32) < 1e-12
    assert by["wide"].overhead == 0.0


def test_scale_channel_overhead_falls_as_the_block_grows():
    """A longer microscaling block makes `shared` cheaper; `wide` is flat.

    This is the trade the model exists to expose: the case for wide wires is a
    SHORT block, and §4d said the accuracy case is a block of ~32. So the two
    pull in the same direction, which is worth being able to see.
    """
    from model.fp4_scale_channel import analyse

    overheads = [analyse(side=128, block=b)["channels"][1].overhead
                 for b in (16, 32, 64)]
    assert overheads == sorted(overheads, reverse=True), overheads
    for b, ov in zip((16, 32, 64), overheads):
        assert abs(ov - 2.0 / b) < 1e-12

    # Wide's cost is independent of the block length: that is the difference.
    wides = [analyse(side=128, block=b)["channels"][0].wire_bytes
             for b in (16, 32, 64)]
    assert wides[0] == wides[1] == wides[2]


def test_scale_channel_worse_at_fp4_than_int8():
    """Halving the data makes the SHARED channel worse, not better.

    This is the counter-intuitive result and the reason the model is worth
    having: the exponent side-band does not shrink with the codes. At int8 a
    stolen step carries exactly the exponents one block needs (ratio 1); at FP4
    the exponent is twice the code, so it takes two.
    """
    from model.fp4_scale_channel import analyse

    i8 = analyse(side=128, code_bits=8)["channels"][1].overhead
    f4 = analyse(side=128, code_bits=4)["channels"][1].overhead
    assert i8 < f4, (i8, f4)
    assert abs(i8 - 1.0 / 32) < 1e-12
    assert abs(f4 - 2.0 / 32) < 1e-12
    assert abs(f4 / i8 - 2.0) < 1e-12


def test_block_exponent_span_is_small_but_outlier_driven():
    """The measured exponent span, and the fact that outliers drive it.

    `make fp4-exp` claims a 4-bit exponent would suffice on the accuracy
    model's own weight distribution. That is a 2x claim about the `shared`
    channel's cost (§4i), so it is pinned here: if the quantiser's block
    scaling ever changed -- or the fixture's outlier assumption drifted -- the
    claim would silently stop being true.
    """
    from model.fp4_exp_bits import exponent_span, outlier_weights

    r = exponent_span(outlier_weights(), block=32)
    assert r["span"] <= 8, (
        f"weight exponent span is {r['span']}, wider than expected; the "
        f"4-bit-suffices claim rests on it being small")
    assert r["bits_needed"] <= 4

    # Activations are tighter than weights: they have no 20x outliers here.
    rng_span = exponent_span(
        __import__("numpy").random.default_rng(7).normal(0, 1, (32, 512)) + 0.5,
        block=32)
    assert rng_span["span"] <= r["span"]


def test_block_exponent_span_moves_with_outlier_strength():
    """The span is outlier-driven, which is the caveat the report states.

    A flat span would mean the measurement says nothing about real weights; a
    monotone one means the sensitivity sweep is meaningful and the finding
    transfers as a RATE even though the absolute numbers do not.
    """
    from model.fp4_exp_bits import exponent_span, outlier_weights

    spans = [exponent_span(outlier_weights(outlier_mult=m), block=32)["span"]
             for m in (5, 20, 100, 1000)]
    assert spans == sorted(spans), (
        f"span should grow with outlier strength, got {spans}")
    # Even at 1000x the span stays inside 4 bits -- that is what makes the
    # finding robust enough to report at all.
    assert spans[-1] <= 16


def test_fp4_l2_rate_reproduces_the_design_point_baseline():
    """The check must reproduce §1e's 76% and 152% before anything it adds counts.

    Packaging this as a model rather than a scratch calculation exists so
    this assertion can exist: if the density line or the baseline ever drift, the
    new number (80.8%) would be wrong in a way nobody would notice. Anchoring
    on the two published points is what makes the fourth row trustworthy.
    """
    from model.fp4_l2_rate import SCHEMES

    i8r1, i8r2 = SCHEMES[0], SCHEMES[1]
    assert abs(i8r1.pct_of_density - 76.0) < 0.05
    assert abs(i8r2.pct_of_density - 152.0) < 0.1


def test_fp4_exponent_cost_is_real_but_does_not_flip_the_decision():
    """The exponent widens the L2 rate -- but FP4 + R=2 still fits and int8 doesn't.

    Both halves matter. A model that only showed the 80.8% would look like a
    problem; one that only showed "FP4 fits" would hide that §1e's 76.0% is
    4.00-bit arithmetic.
    """
    from model.fp4_l2_rate import SCHEMES

    free, real, i8r2, narrow = SCHEMES[2], SCHEMES[3], SCHEMES[1], SCHEMES[4]

    # free vs real: the exponent costs something
    assert real.bits_per_element > free.bits_per_element
    assert real.pct_of_density > free.pct_of_density
    assert abs(real.bits_per_element - 4.25) < 1e-12
    assert abs(real.pct_of_density - 80.8) < 0.1

    # ... but the ranking is unchanged
    assert not i8r2.buildable
    assert real.buildable
    assert narrow.pct_of_density < real.pct_of_density


def test_block_exponent_is_not_recoverable_from_codes():
    """Two blocks a power of two apart quantise to IDENTICAL codes.

    This is the proof that `model/fp4_l2_rate.py`'s escape route is closed: the
    loader cannot derive the exponent from the weights it is streaming, because
    the codes do not contain it. The claim is strong, so it is pinned on the
    case that is easiest to check by hand -- 1.0 and 128.0, 2**7 apart.
    """
    from model.fp4_exp_deducible import exponentials_are_lost_by_quantisation

    r = exponentials_are_lost_by_quantisation()
    assert r["codes_identical"], (
        "expected the two blocks to quantise identically; if they do NOT, "
        "the exponent is partly recoverable and the L2 correction is wrong")
    assert r["magnitude_ratio"] == 128.0
    assert r["exp_gap"] == 7.0, r["exp_gap"]


def test_exponent_loss_holds_across_power_of_two_ratios():
    """The proof is not a one-off: ANY power-of-two ratio loses the exponent.

    The single 128x case could be a coincidence of how `amax` happens to land.
    Sweeping the ratio over the whole E8M0 range closes that off, and it is
    also what lets the doc say "no function of the codes" rather than "this
    particular pair".
    """
    import numpy as np
    from model.precision import FP4_E2M1, quant_blockfloat

    for shift in (1, 3, 7, 12):
        lo, hi = 1.0, float(2 ** shift)
        x = np.concatenate([np.full(32, lo), np.full(32, hi)])
        codes, scales = quant_blockfloat(x, FP4_E2M1, 32, scale_fmt="pow2")
        assert np.array_equal(codes[:32], codes[32:]), (
            f"2^{shift} ratio did not quantise identically")
        gap = np.log2(float(scales[1])) - np.log2(float(scales[0]))
        assert abs(gap - shift) <= 1, (
            f"2^{shift} ratio gave an exponent gap of {gap}, which suggests "
            f"the quantiser is not applying the ratio to the exponent")
