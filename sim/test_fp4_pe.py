"""cocotb testbench for fp4_pe: the e2m1 datapath against `precision.py`.

THE ONE CLAIM THIS BENCH EXISTS TO SETTLE
That the FP4 PE is *exactly* right, not approximately. `docs/fp4-datapath.md`
warned that a float datapath would turn fifteen bit-exact benches into
tolerance benches. It turns out not to have to: every e2m1 magnitude is a
multiple of 0.5, so the multiply is exact in integers and the accumulator only
needs two fractional bits. If this bench passes with `==`, the warning's
premise was wrong and the other benches can stay exact.

The golden model is not reimplemented here. It calls `model/precision.py`,
the same module `make accuracy` uses, so the RTL is checked against the
numeric contract rather than against a second transcription of it.

ACCUMULATOR SCALING
The DUT accumulates in quarters (see rtl/fp4_pe.sv): `acc == 4 * sum(products)`.
The comparison below multiplies the golden sum by 4 rather than dividing the
hardware result, so a real hardware error cannot be hidden by rounding.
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


# The 16 e2m1 codes, in code order, decoded by the *reference* model. The DUT's
# decode table is checked against this and nothing else.
CODE_VALUES = [float(round_to_format(np.float64(v), FP4_E2M1)) for v in
               [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]


def code_to_value(code: int) -> float:
    sign = -1.0 if (code & 0b1000) else 1.0
    return sign * CODE_VALUES[code & 0b0111]


def pack(values):
    word = 0
    for i, v in enumerate(values):
        word |= (v & 0xF) << (4 * i)
    return word


async def reset(dut):
    dut.rst_n.value = 0
    dut.en.value = 0
    dut.clear_in.value = 0
    dut.a_in.value = 0
    dut.b_in.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def run_macs(dut, a_codes, b_codes, clear_first=False):
    """Feed one (a, b) pair per cycle and return the raw accumulator.

    `clear_first` asserts the clear wavefront on the first pair, so the result
    is that run's products alone. Without it the PE accumulates on top of
    whatever it held before -- which is what the dot-product test wants and
    what the single-product probes must NOT do, since they reuse one PE across
    many cases.

    No extra cycle after the loop: the accumulator updates on the rising edge
    that consumes the last pair, so another enabled edge would re-accumulate
    the same product with the operands still driven.
    """
    for i, (a, b) in enumerate(zip(a_codes, b_codes)):
        dut.a_in.value = a & 0xF
        dut.b_in.value = b & 0xF
        dut.clear_in.value = 1 if (clear_first and i == 0) else 0
        dut.en.value = 1
        await RisingEdge(dut.clk)

    dut.clear_in.value = 0
    dut.en.value = 0
    await Timer(1, units="ns")
    return int(dut.acc_out.value)


def to_signed(value: int, width: int) -> int:
    return value - (1 << width) if value >= (1 << (width - 1)) else value


@cocotb.test()
async def test_decode_against_precision_module(dut):
    """Every one of the 16 codes must decode to the reference value.

    The DUT has a hand-coded table because an explicit exponent datapath would
    cost a shifter. This is the check that the table IS the format and not a
    transcription of it: it multiplies each code by 1.0 and reads the product
    back, so the decode is measured, not asserted.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    for code in range(16):
        got_q = await run_macs(dut, [code], [0b0010], clear_first=True)
        got = to_signed(got_q, 32) / 4.0
        want = code_to_value(code)
        assert abs(got - want) < 1e-9, (
            f"code {code:04b} decoded to {got}, precision.py says {want}")


@cocotb.test()
async def test_products_are_exact(dut):
    """All 256 code pairs, each product compared with `==` after unscaling.

    This is the assertion the impact list said would have to become a
    tolerance. If it holds, FP4 does not cost the other benches their
    exactness.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    for a in range(16):
        for b in range(16):
            got_q = await run_macs(dut, [a], [b], clear_first=True)
            got = to_signed(got_q, 32)
            # Golden product in accumulator units: value(a)*value(b) * 4.
            want = round(code_to_value(a) * code_to_value(b) * 4.0)
            assert got == want, (
                f"{code_to_value(a)} * {code_to_value(b)}: acc {got}/4 "
                f"!= {want}/4")


@cocotb.test()
async def test_accumulation_is_exact_over_a_full_block(dut):
    """A 32-term dot product, the smallest block the design uses.

    A single product being exact does not prove the sum is: the fractional bits
    are where a truncating accumulator would lose the odd quarters. Summing 32
    odd-half products drives every rounding error a truncated design could make.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    rng = np.random.default_rng(11)
    a_codes = rng.integers(0, 16, 32).tolist()
    b_codes = rng.integers(0, 16, 32).tolist()

    got_q = await run_macs(dut, a_codes, b_codes)
    got = to_signed(got_q, 32)

    want = sum(round(code_to_value(a) * code_to_value(b) * 4.0)
               for a, b in zip(a_codes, b_codes))
    assert got == want, (
        f"32-term dot product: acc {got}/4 != {want}/4 "
        f"(difference {got - want} quarters)")


@cocotb.test()
async def test_clear_wavefront_reloads(dut):
    """`clear_in` loads instead of accumulating, on the cycle it arrives.

    The array depends on this: the clear wavefront must overwrite whatever the
    PE accumulated before its first real MAC. Driving garbage, then clearing,
    then one real product produces exactly the one real product.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    # Accumulate garbage: three large products.
    for _ in range(3):
        dut.a_in.value = 0b0111   # 6.0
        dut.b_in.value = 0b0111
        dut.en.value = 1
        await RisingEdge(dut.clk)

    # Clear with a small product: 0.5 * 0.5 = 0.25.
    dut.a_in.value = 0b0001
    dut.b_in.value = 0b0001
    dut.clear_in.value = 1
    dut.en.value = 1
    await RisingEdge(dut.clk)
    dut.clear_in.value = 0
    dut.en.value = 0
    await Timer(1, units="ns")

    got = to_signed(int(dut.acc_out.value), 32)
    want = round(0.5 * 0.5 * 4.0)   # = 1 quarter
    assert got == want, (
        f"after clear, acc {got}/4 != {want}/4; the clear did not overwrite "
        f"the pre-clear accumulation")


@cocotb.test()
async def test_systolic_shift_passes_operands(dut):
    """a_out/b_out are the operands delayed by one cycle.

    The mesh's correctness lives entirely in this register stage: if it did
    not shift, every PE would see the diagonal's operands instead of its own.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    dut.a_in.value = 0b0101
    dut.b_in.value = 0b1010
    dut.en.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, units="ns")
    assert int(dut.a_out.value) == 0b0101, "a_out did not follow a_in"
    assert int(dut.b_out.value) == 0b1010, "b_out did not follow b_in"

    dut.a_in.value = 0b0011
    dut.b_in.value = 0b1100
    await RisingEdge(dut.clk)
    await Timer(1, units="ns")
    assert int(dut.a_out.value) == 0b0011, "a_out did not shift on"
    assert int(dut.b_out.value) == 0b1100, "b_out did not shift on"
    dut.en.value = 0
