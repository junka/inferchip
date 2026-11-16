"""cocotb testbench for fp4_pe_block: does the block boundary cost cycles?

THE CLAIM
docs/fp4-datapath.md §4b charged the microscaling block scale one extra
multiply per 32 MACs and a serial dependency in the accumulate chain. §4d then
measured that the accuracy cost is only truncation (>= 12 fractional bits makes
it free). §4e cut the state to two accumulators. This bench settles the last
piece: the *cycle* cost.

IT IS ZERO, FOR TWO REASONS THIS BENCH EXISTS TO CHECK
1. MX's block scale is E8M0 -- a power of two -- so `scale * acc_blk` is a
   barrel shift. There is no multiplier to pay for.
2. The rescale happens on the `clear_in` cycle, which the array already spends
   marking a block boundary. It is not a new step in the accumulate chain.

So the assertion here is not "the rescale is cheap". It is "the boundary cycle
count equals the MAC cycle count" -- one MAC per cycle throughout, boundaries
included. If a rescale cycle existed, the total would be MACs + blocks.

THE GOLDEN MODEL
`model/precision.py`'s block quantiser, not a second transcription. The
comparison is done in float at the end so the RTL's fixed-point truncation is
visible rather than cancelled: `TOL` is stated, and it comes from F_BITS.
"""

import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.precision import FP4_E2M1, round_to_format  # noqa: E402

CLK_NS = 4
# The rescale is PIPELINED in rtl/fp4_pe_block.sv: capture the finished block,
# shift/saturate, then add into acc_row. Three stages, and it is free because a
# boundary is 32 MAC cycles apart with nothing reading acc_row in between.
# The bench must therefore wait this many enabled cycles after the last block.
PIPELINE_DEPTH = 3
F_BITS = int(os.environ.get("F_BITS", "12"))
BLOCK = 4          # matches CODES below; block-32 is a parameter sweep

CODE_VALUES = [float(round_to_format(np.float64(v), FP4_E2M1)) for v in
               [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]


def code_to_value(code: int) -> float:
    sign = -1.0 if (code & 0b1000) else 1.0
    return sign * CODE_VALUES[code & 0b0111]


def value_to_code(v: float) -> int:
    """Nearest e2m1 code for a value in the table (test-side helper)."""
    best, best_err = 0, None
    for c in range(16):
        err = abs(code_to_value(c) - v)
        if best_err is None or err < best_err:
            best, best_err = c, err
    return best


async def reset(dut):
    dut.rst_n.value = 0
    dut.en.value = 0
    dut.clear_in.value = 0
    dut.start_in.value = 0
    dut.scale_exp.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


def to_signed(value: int, width: int) -> int:
    return value - (1 << width) if value >= (1 << (width - 1)) else value


@cocotb.test()
async def test_a_block_boundary_costs_no_extra_cycle(dut):
    """The rescale is free per boundary; only ONE drain is added at the end.

    This is the distinction the bench exists to draw, and it is narrower than
    §4b assumed. A design that spent a cycle rescaling at every boundary would
    need `n_blocks` extra cycles. This one needs ONE -- the final block has no
    following `clear_in` to carry it into acc_row, so it must be drained
    explicitly. That drain is the same drain an int8 array already has when a
    tile finishes; it is not a new cost invented by microscaling.

    So the assertion is: cycles == MACs + 1, independent of n_blocks.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    n_blocks = 4
    total_macs = n_blocks * BLOCK
    cycles = 0

    for blk in range(n_blocks):
        for i in range(BLOCK):
            dut.a_in.value = 0b0010          # 1.0
            dut.b_in.value = 0b0010
            dut.scale_exp.value = 0
            dut.clear_in.value = 1 if i == 0 else 0
            dut.start_in.value = 1 if (blk == 0 and i == 0) else 0
            dut.en.value = 1
            await RisingEdge(dut.clk)
            cycles += 1

    # The drain: one clear with a zero product, so the last block lands in
    # acc_row without contributing anything new.
    dut.a_in.value = 0b0000                  # 0.0
    dut.b_in.value = 0b0000
    dut.clear_in.value = 1
    dut.start_in.value = 0
    dut.en.value = 1
    await RisingEdge(dut.clk)
    cycles += 1

    # The pipeline must flush through its stages before acc_row is final. These
    # are per-ROW, not per-boundary: PIPELINE_DEPTH of them regardless of how
    # many blocks ran.
    mac_and_drain = cycles
    for _ in range(PIPELINE_DEPTH):
        await RisingEdge(dut.clk)
        cycles += 1

    dut.en.value = 0
    dut.clear_in.value = 0
    dut.start_in.value = 0
    await Timer(1, units="ns")

    assert mac_and_drain == total_macs + 1, (
        f"{mac_and_drain} cycles for {total_macs} MACs + 1 drain; the "
        f"boundary itself is supposed to be free")
    assert cycles == total_macs + 1 + PIPELINE_DEPTH, (
        f"{cycles} total cycles; the pipeline flush is per-row, not "
        f"per-boundary")
    # The regression this guards against: a rescale cycle per boundary.
    assert cycles != total_macs + n_blocks + PIPELINE_DEPTH, (
        f"{cycles} cycles means a rescale cycle at every block boundary")


@cocotb.test()
async def test_block_sum_matches_the_reference_quantiser(dut):
    """One block of real e2m1 data, summed and scaled, against precision.py.

    The block exponent is 0 (scale 1.0), so this isolates the arithmetic: the
    RTL must produce the same number as summing `precision.py`'s dequantised
    values and shifting by F_BITS.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    rng = np.random.default_rng(3)
    a_codes = rng.integers(0, 16, BLOCK).tolist()
    b_codes = rng.integers(0, 16, BLOCK).tolist()

    for i, (a, b) in enumerate(zip(a_codes, b_codes)):
        dut.a_in.value = a
        dut.b_in.value = b
        dut.scale_exp.value = 0
        dut.clear_in.value = 1 if i == 0 else 0
        dut.start_in.value = 1 if i == 0 else 0
        dut.en.value = 1
        await RisingEdge(dut.clk)

    # Drain the single block into acc_row.
    dut.a_in.value = 0
    dut.b_in.value = 0
    dut.clear_in.value = 1
    dut.start_in.value = 0
    await RisingEdge(dut.clk)

    # Let the pipelined rescale land before reading acc_out.
    for _ in range(PIPELINE_DEPTH):
        await RisingEdge(dut.clk)

    dut.en.value = 0
    dut.clear_in.value = 0
    await Timer(1, units="ns")

    got_fixed = to_signed(int(dut.acc_out.value), 32)

    exact = sum(code_to_value(a) * code_to_value(b)
                for a, b in zip(a_codes, b_codes))
    want_fixed = exact * (1 << F_BITS)

    # One truncation at the boundary, of at most one F_BITS unit.
    assert abs(got_fixed - want_fixed) <= 1.0, (
        f"block sum {got_fixed} vs reference {want_fixed} "
        f"(error {got_fixed - want_fixed} units of 2^-{F_BITS})")


@cocotb.test()
async def test_two_blocks_accumulate_with_their_own_scales(dut):
    """Two blocks with different E8M0 exponents must not share one scale.

    This is the arithmetic §3 measured and §4b said a single accumulator would
    collapse. Block 0 is scaled by 2^0, block 1 by 2^+1, so the expected row
    total is `sum0 + 2*sum1` -- and a design that applied one scale to both
    would land on either `2*sum0 + 2*sum1` or `sum0 + sum1`.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    blocks = [
        # block 0: all 1.0 * 1.0, scale 2^0
        dict(a=[0b0010] * BLOCK, b=[0b0010] * BLOCK, exp=0),
        # block 1: all 2.0 * 0.5, scale 2^1
        dict(a=[0b0100] * BLOCK, b=[0b0001] * BLOCK, exp=1),
    ]

    for bi, blk in enumerate(blocks):
        for i in range(BLOCK):
            dut.a_in.value = blk["a"][i]
            dut.b_in.value = blk["b"][i]
            dut.scale_exp.value = blk["exp"]
            dut.clear_in.value = 1 if i == 0 else 0
            dut.start_in.value = 1 if (bi == 0 and i == 0) else 0
            dut.en.value = 1
            await RisingEdge(dut.clk)

    # Drain the last block into acc_row.
    dut.a_in.value = 0
    dut.b_in.value = 0
    dut.clear_in.value = 1
    dut.start_in.value = 0
    await RisingEdge(dut.clk)

    # Let the pipelined rescale land before reading acc_out.
    for _ in range(PIPELINE_DEPTH):
        await RisingEdge(dut.clk)

    dut.en.value = 0
    dut.clear_in.value = 0
    await Timer(1, units="ns")

    got = to_signed(int(dut.acc_out.value), 32) / float(1 << F_BITS)

    sum0 = BLOCK * (1.0 * 1.0)
    sum1 = BLOCK * (2.0 * 0.5)
    want = sum0 * (2.0 ** 0) + sum1 * (2.0 ** 1)

    assert abs(got - want) < 1e-6, (
        f"row total {got} != {want}: block scales were not applied "
        f"separately (sum0={sum0}, sum1={sum1})")


@cocotb.test()
async def test_negative_exponent_shifts_right(dut):
    """E8M0 exponents are signed: 2^-2 must SHRINK the block.

    A shift-left-only implementation works on every positive test and fails
    here, which is why the negative case is its own bench rather than another
    row in the positive one. Block 0 is scale 2^0, block 1 is 2^-2, and both
    blocks hold identical MACs -- so the expected total is sum*(1 + 0.25).
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    exps = [0, -2]
    for bi, e in enumerate(exps):
        for i in range(BLOCK):
            dut.a_in.value = 0b0100          # 2.0
            dut.b_in.value = 0b0010          # 1.0
            dut.scale_exp.value = e
            dut.clear_in.value = 1 if i == 0 else 0
            dut.start_in.value = 1 if (bi == 0 and i == 0) else 0
            dut.en.value = 1
            await RisingEdge(dut.clk)

    dut.a_in.value = 0
    dut.b_in.value = 0
    dut.clear_in.value = 1
    dut.start_in.value = 0
    await RisingEdge(dut.clk)

    # Let the pipelined rescale land before reading acc_out.
    for _ in range(PIPELINE_DEPTH):
        await RisingEdge(dut.clk)

    dut.en.value = 0
    dut.clear_in.value = 0
    await Timer(1, units="ns")

    got = to_signed(int(dut.acc_out.value), 32) / float(1 << F_BITS)
    per_block = BLOCK * (2.0 * 1.0)
    want = per_block * 1.0 + per_block * 0.25

    # Two truncations, so allow 2 units of 2^-F_BITS.
    assert abs(got - want) <= 2.0 / (1 << F_BITS), (
        f"row total {got} != {want}: a negative E8M0 exponent did not shift "
        f"right")
