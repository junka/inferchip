"""cocotb bench for fp4_array in GEMV mode (R_SPLIT > 1).

WHY THIS IS A SEPARATE MODULE
The GEMM benches in test_fp4_array.py drive A so that each ROW gets its own
values and the array flows them right. In GEMV mode the array does the
opposite: A is ONE scalar per segment, broadcast to every column, because there
is a single output row and the split gives each of the first R rows a different
contiguous k-chunk. Driving a GEMM stimulus at a GEMV-configured DUT produces a
confident wrong answer, so the two shapes do not belong in one file.

WHAT IS UNDER TEST
The three changes fp4_array inherits from sys_array, each of which sys_array
records as forced by a measurement:

  * B injected per SEGMENT (row r < R gets its own chunk) rather than flowing
    down from row 0. Wrong version: every segment sees segment 0's weights.
  * A BROADCAST across a segment's columns rather than flowing right. Wrong
    version: column c loses c MACs, so a segment's columns come back as K-2c.
  * clear/start injected at EACH segment head. Wrong version: the boundary
    arrives at column c on cycle c and the first c products are unscaled.

Each wrong version has a distinct signature, and the assertions name them.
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
R = int(os.environ.get("R_SPLIT", "2"))
F_BITS = int(os.environ.get("F_BITS", "12"))
PIPELINE_DEPTH = 3

CODE_VALUES = [float(round_to_format(np.float64(v), FP4_E2M1)) for v in
               [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]


def code_to_value(code: int) -> float:
    sign = -1.0 if (code & 0b1000) else 1.0
    return sign * CODE_VALUES[code & 0b0111]


def to_signed(value: int, width: int) -> int:
    return value - (1 << width) if value >= (1 << (width - 1)) else value


async def reset(dut):
    dut.rst_n.value = 0
    dut.en.value = 0
    dut.clear.value = 0
    dut.start.value = 0
    dut.a_code_packed.value = 0
    dut.b_code_packed.value = 0
    dut.a_exp_packed.value = 0
    dut.b_exp_packed.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def drive_gemv(dut, a_codes, b_codes, seg_len):
    """Drive R segments of `seg_len` reduction indices each.

    a_codes[j][k]  -- segment j's activation for its k-th index (shared by all
                      columns of that segment: this IS the broadcast).
    b_codes[j][k][c] -- segment j's weight, column c.
    """
    steps = seg_len + 2 * (S - 1)
    for t in range(steps):
        a_pack = b_pack = 0
        for row in range(S):
            if row < R and t < seg_len:
                a_pack |= (a_codes[row][t] & 0xF) << (4 * row)
        for seg in range(R):
            for c in range(S):
                if t < seg_len:
                    b_pack |= (b_codes[seg][t][c] & 0xF) << (4 * (seg * S + c))
        dut.a_code_packed.value = a_pack
        dut.b_code_packed.value = b_pack
        dut.a_exp_packed.value = 0
        dut.b_exp_packed.value = 0
        dut.clear.value = 1 if t == 0 else 0
        dut.start.value = 1 if t == 0 else 0
        dut.en.value = 1
        await RisingEdge(dut.clk)

    # THE LAST BLOCK NEEDS A DRAINING CLEAR. fp4_pe_block's clear both starts
    # the next block and rescales the finished one into acc_row, so a chunk
    # with only the t=0 clear is never drained and acc_row stays 0. This is the
    # same tail every FP4 bench needs, and forgetting it here produced a
    # confident all-zero answer.
    dut.a_code_packed.value = 0
    dut.b_code_packed.value = 0
    dut.clear.value = 1
    dut.start.value = 0
    dut.en.value = 1
    await RisingEdge(dut.clk)
    dut.clear.value = 0

    for _ in range(PIPELINE_DEPTH):
        await RisingEdge(dut.clk)
    dut.en.value = 0
    dut.start.value = 0
    await Timer(1, units="ns")
    return int(dut.acc_packed.value)


def pe(raw, r, c):
    return to_signed((raw >> (32 * (r * S + c))) & 0xFFFFFFFF, 32)


@cocotb.test()
async def test_each_segment_computes_its_own_chunk(dut):
    """Segment j's row must equal the dot product of ITS OWN chunk.

    The strongest single check: A and B both differ per segment AND per column,
    so a segment swap, a column swap, or a segment-0 broadcast all produce a
    different number. Rows >= R are not checked -- they hold nothing in GEMV.
    """
    if R < 2:
        return
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    L = 8
    rng = np.random.default_rng(17)
    a = [[int(x) for x in rng.integers(0, 16, L)] for _ in range(R)]
    b = [[[int(x) for x in rng.integers(0, 16, S)] for _ in range(L)]
         for _ in range(R)]

    raw = await drive_gemv(dut, a, b, L)

    for seg in range(R):
        for c in range(S):
            got = pe(raw, seg, c)
            exact = sum(code_to_value(a[seg][k]) * code_to_value(b[seg][k][c])
                        for k in range(L))
            want = exact * (1 << F_BITS)
            tol = max(1.0, abs(want) * 3.0 / (1 << F_BITS))
            assert abs(got - want) <= tol, (
                f"seg{seg} col{c}: got {got}, want {exact}*2^{F_BITS}. "
                f"If got is short by about c products, the A broadcast is "
                f"missing (sys_array measured K-2c for exactly that); if it "
                f"matches seg0's answer, the per-segment B injection is.")


@cocotb.test()
async def test_segments_are_disjoint_not_repeated(dut):
    """Two segments given DIFFERENT data must not produce the same row.

    A cheap, sharp discriminator: if B were taken from row 0 for every segment
    (the classic GEMV wiring mistake), both rows would be identical. Comparing
    against a golden model would already catch that, but this states the
    failure mode explicitly so a future reader does not re-derive it.
    """
    if R < 2:
        return
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    L = 4
    # Segment 0 all 1.0*1.0, segment 1 all 2.0*2.0 -- sums differ by 4x.
    a = [[0b0010] * L for _ in range(R)]
    b = [[[0b0010] * S for _ in range(L)] for _ in range(R)]
    a[1] = [0b0100] * L                     # 2.0
    b[1] = [[0b0100] * S for _ in range(L)]  # 2.0

    raw = await drive_gemv(dut, a, b, L)

    seg0 = pe(raw, 0, 0)
    seg1 = pe(raw, 1, 0)
    assert seg0 == L * 1.0 * (1 << F_BITS), seg0
    assert seg1 == L * 4.0 * (1 << F_BITS), seg1
    assert seg1 != seg0, (
        "segments returned the same value for deliberately different data -- "
        "B is not being injected per segment")
