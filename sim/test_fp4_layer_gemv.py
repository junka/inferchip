"""cocotb bench for fp4_layer in GEMV mode: feeder -> mesh -> gemv_reduce.

WHY THIS NEEDS ITS OWN FILE
test_fp4_layer drives a GEMM: every row gets its own A and the drain presents S
rows. An R_SPLIT>1 build does the opposite -- one A broadcast per segment, and
the drain presents ONE row after gemv_reduce adds the partials. Pointing a GEMM
stimulus at it produces a confident wrong number, the same mistake the
array-level benches made, which is why those live in two files as well.

THE TAIL MATTERS TWICE HERE
fp4_pe_block's clear drains the finished block into acc_row, so the last block
needs a draining clear. On top of that, gemv_reduce only starts summing when
`drain` is pulsed and takes R cycles to walk the partial rows. So: stream, let
done assert, settle the rescale pipeline, then pulse drain.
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
S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
R = int(os.environ.get("R_SPLIT", "2"))
F_BITS = int(os.environ.get("F_BITS", "12"))
LD_WAYS = int(os.environ.get("LD_WAYS", "1"))
PIPELINE_DEPTH = 3

CODE_VALUES = [float(round_to_format(np.float64(v), FP4_E2M1)) for v in
               [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]


def code_to_value(code):
    sign = -1.0 if (code & 0b1000) else 1.0
    return sign * CODE_VALUES[code & 0b0111]


def to_signed(value, width):
    return value - (1 << width) if value >= (1 << (width - 1)) else value


def pack(codes):
    w = 0
    for i, c in enumerate(codes):
        w |= (c & 0xF) << (4 * i)
    return w


async def reset(dut):
    dut.rst_n.value = 0
    for n in ("ld_en", "start", "drain"):
        getattr(dut, n).value = 0
    for n in ("ld_k", "ld_buf_sel", "ld_a_data", "ld_b_data",
              "ld_a_exp", "ld_b_exp", "kb_ready"):
        getattr(dut, n).value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def run_gemv(dut, a_codes, b_codes):
    """Load one k-block, stream it, reduce the R partials, return the row."""
    for k0 in range(0, K_BLOCK, LD_WAYS):
        a_lanes = [0] * (S * LD_WAYS)
        b_lanes = [0] * (S * LD_WAYS)
        for w in range(LD_WAYS):
            k = k0 + w
            if k >= K_BLOCK:
                continue
            for bank in range(S):
                a_lanes[w * S + bank] = a_codes[k]
                b_lanes[w * S + bank] = b_codes[k][bank]
        dut.ld_a_data.value = pack(a_lanes)
        dut.ld_b_data.value = pack(b_lanes)
        dut.ld_a_exp.value = 0
        dut.ld_b_exp.value = 0
        dut.ld_k.value = k0
        dut.ld_buf_sel.value = 0
        dut.ld_en.value = 1
        await RisingEdge(dut.clk)
    dut.ld_en.value = 0
    dut.kb_ready.value = 1

    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    for _ in range(2000):
        await Timer(1, units="ns")
        if int(dut.done.value):
            break
        await RisingEdge(dut.clk)
    else:
        raise AssertionError("reduction never asserted done")

    for _ in range(PIPELINE_DEPTH):
        await RisingEdge(dut.clk)

    dut.drain.value = 1
    await RisingEdge(dut.clk)
    dut.drain.value = 0

    word = None
    for _ in range(200):
        await Timer(1, units="ns")
        if int(dut.drain_valid.value):
            word = int(dut.drain_data.value)
        if int(dut.drain_done.value):
            break
        await RisingEdge(dut.clk)
    else:
        raise AssertionError("drain never finished")
    assert word is not None, "drain_done without any valid data"
    return word


@cocotb.test()
async def test_gemv_reduces_to_one_row(dut):
    """The drained row is the FULL-k dot product, not a partial sum.

    If the handoff is wrong the answer is either one segment's chunk (a short
    sum) or the sum of R identical chunks (R times too big). Both look
    plausible, which is why the golden model is exact.
    """
    if R < 2:
        return
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    rng = np.random.default_rng(23)
    a = [int(x) for x in rng.integers(0, 16, K_BLOCK)]
    b = [[int(x) for x in rng.integers(0, 16, S)] for _ in range(K_BLOCK)]

    word = await run_gemv(dut, a, b)

    for c in range(S):
        got = to_signed((word >> (32 * c)) & 0xFFFFFFFF, 32)
        exact = sum(code_to_value(a[k]) * code_to_value(b[k][c])
                    for k in range(K_BLOCK))
        want = exact * (1 << F_BITS)
        tol = max(1.0, abs(want) * 3.0 / (1 << F_BITS))
        assert abs(got - want) <= tol, (
            f"col{c}: got {got}, want {exact}*2^{F_BITS}. A value near one "
            f"segment's chunk means gemv_reduce did not add the partials; near "
            f"R times the answer means a segment was counted twice.")


@cocotb.test()
async def test_gemv_unequal_segments_still_sum(dut):
    """Segment 0 much larger than the rest, so a dropped segment is unmissable.

    Random data makes the segments statistically similar, so a bug that DROPPED
    one would look like a small error. This makes it a 6x difference.
    """
    if R < 2:
        return
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    seg = K_BLOCK // R
    a = [0b0010] * K_BLOCK
    b = [[0b0010] * S for _ in range(K_BLOCK)]
    for k in range(seg):
        b[k] = [0b0111] * S        # 6.0 instead of 1.0

    word = await run_gemv(dut, a, b)

    want_exact = seg * 6.0 + (K_BLOCK - seg) * 1.0
    for c in range(S):
        got = to_signed((word >> (32 * c)) & 0xFFFFFFFF, 32)
        want = want_exact * (1 << F_BITS)
        tol = max(1.0, abs(want) * 3.0 / (1 << F_BITS))
        assert abs(got - want) <= tol, (
            f"col{c}: got {got}, want {want_exact}*2^{F_BITS}. If the answer "
            f"is {seg * 6.0} only, segment 0 was the only one counted.")
