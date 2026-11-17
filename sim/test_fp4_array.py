"""cocotb testbench for fp4_array: the whole S x S mesh against a golden model.

WHAT THIS BENCH DECIDES
fp4_pe and fp4_pe_block were tested in isolation, where skew does not exist.
The array is where skew lives, and skew is where the block scale becomes hard:
at S=128 the mesh is 2S-2 = 254 cycles deep, which is EIGHT microscaling blocks.
A PE at (127,127) is still on block i while PE(0,0) is on block i+7, so the
block exponent cannot be broadcast -- it has to travel with the operand it
scales.

The third bench below is the one that decides this: A's exponent varies by ROW
and B's by COLUMN, so every output element has a different scale. A broadcast
implementation would fail it; a mesh that accidentally accumulated the summed
exponent down a row would fail it too.

SCHEDULING CONTRACT (inherited from sys_array.sv)
    cycle 0        start + clear pulsed with the first (a, b)
    cycle t        a_in[r] = A[r][t-r], b_in[c] = B[t-c][c]
plus PIPELINE_DEPTH cycles for the row accumulator to settle.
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
F_BITS = int(os.environ.get("F_BITS", "12"))
PIPELINE_DEPTH = 3

CODE_VALUES = [float(round_to_format(np.float64(v), FP4_E2M1)) for v in
               [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]


def code_to_value(code: int) -> float:
    sign = -1.0 if (code & 0b1000) else 1.0
    return sign * CODE_VALUES[code & 0b0111]


def to_signed(value: int, width: int) -> int:
    return value - (1 << width) if value >= (1 << (width - 1)) else value

def gemm_only():
    """Skip a GEMM-shaped bench when the DUT is configured as a GEMV.

    NOT a convenience skip. With R_SPLIT>1 the array broadcasts A across each
    segment's columns instead of flowing it right, so a GEMM stimulus is being
    driven into a machine that no longer speaks GEMM. Running these reported a
    "skew error" at PE(0,1) -- the right answer to the wrong question.
    """
    if int(os.environ.get("R_SPLIT", "1")) != 1:
        raise cocotb.result.SkipTest("GEMM-only bench, DUT is R_SPLIT>1")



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


async def drive(dut, a_codes, b_codes, e_a, e_b, K, n_blocks=1):
    """Drive one tile under the skew contract, then let it settle.

    a_codes[r][k], b_codes[k][c] -- 4-bit codes.
    e_a[r], e_b[c]               -- per-OPERAND block exponents (signed).

    WHEN `clear` IS PULSED, AND WHY IT IS IN DRIVER TIME
    clear does two jobs in fp4_pe_block: it rescales the block just finished
    into acc_row, and it starts the next block. So there is one pulse at every
    block boundary INCLUDING the end of the last block -- that final pulse is
    the only way the last block gets drained.

    The pulse is issued in DRIVER time: `clear` presented at driver cycle t
    reaches PE(r,c) at cycle t+r+c, and PE(r,c) finishes block b's k at driver
    cycle b*K+r+c. So a pulse at driver cycle b*K lands exactly on every PE's
    boundary -- the wavefront skew does the alignment, which is the whole
    reason clear travels the mesh instead of being broadcast.
    """
    total = n_blocks * K + 2 * (S - 1)
    for t in range(total):
        a_pack = b_pack = 0
        a_exp = b_exp = 0
        for r in range(S):
            k = t - r
            if 0 <= k < n_blocks * K:
                a_pack |= (a_codes[r][k % K] & 0xF) << (4 * r)
                a_exp |= (e_a[r] & 0xFF) << (8 * r)
        for c in range(S):
            k = t - c
            if 0 <= k < n_blocks * K:
                b_pack |= (b_codes[k % K][c] & 0xF) << (4 * c)
                b_exp |= (e_b[c] & 0xFF) << (8 * c)
        dut.a_code_packed.value = a_pack
        dut.b_code_packed.value = b_pack
        dut.a_exp_packed.value = a_exp
        dut.b_exp_packed.value = b_exp
        # One pulse per block boundary, including the tile's last one.
        dut.clear.value = 1 if (t % K == 0) else 0
        dut.start.value = 1 if t == 0 else 0
        dut.en.value = 1
        await RisingEdge(dut.clk)

    for _ in range(PIPELINE_DEPTH):
        await RisingEdge(dut.clk)
    dut.en.value = 0
    dut.clear.value = 0
    dut.start.value = 0
    await Timer(1, units="ns")
    return int(dut.acc_packed.value)


def pe(raw, r, c):
    return to_signed((raw >> (32 * (r * S + c))) & 0xFFFFFFFF, 32)


@cocotb.test()
async def test_single_block_all_ones(dut):
    """Every PE computes K * 1.0 * 1.0 with exponent 0.

    The simplest shape, and the one that catches skew errors fastest: a wrong
    skew shows up as a column-dependent count (K-2c), which this reads as a
    ragged answer rather than a flat one.
    """
    gemm_only()
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    K = 4
    a = [[0b0010] * K for _ in range(S)]
    b = [[0b0010] * S for _ in range(K)]
    e_a = [0] * S
    e_b = [0] * S
    raw = await drive(dut, a, b, e_a, e_b, K)

    want = round(K * 1.0 * 1.0 * (1 << F_BITS))
    for r in range(S):
        for c in range(S):
            got = pe(raw, r, c)
            assert got == want, (
                f"PE({r},{c}) = {got}/{1 << F_BITS}, want {K}: "
                f"ragged by {got - want} units means the skew is wrong")


@cocotb.test()
async def test_diagonal_data_proves_the_skew(dut):
    """A varies by row and B by column, so only a correct skew matches.

    A mesh that mis-skews by one cycle gets the wrong PRODUCT at every PE, not
    just a wrong count.
    """
    gemm_only()
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    rng = np.random.default_rng(5)
    K = 6
    a = rng.integers(0, 16, (S, K)).tolist()
    b = rng.integers(0, 16, (K, S)).tolist()
    raw = await drive(dut, a, b, [0] * S, [0] * S, K)

    for r in range(S):
        for c in range(S):
            got = pe(raw, r, c)
            exact = sum(code_to_value(a[r][k]) * code_to_value(b[k][c])
                        for k in range(K))
            want = round(exact * (1 << F_BITS))
            assert abs(got - want) <= 1, (
                f"PE({r},{c}) = {got}/{1 << F_BITS}, exact {exact}, "
                f"diff {got - want} units")


@cocotb.test()
async def test_row_and_column_exponents_are_per_operand(dut):
    """A's exponent varies by ROW, B's by COLUMN, and the PE sums them.

    This is the bench's reason for existing. Output (r,c) must be scaled by
    2**(E_A[r] + E_B[c]). A broadcast exponent, or a mesh that accumulated the
    summed exponent down a row, gets a different number at almost every
    position. Critically, a broadcast would still PASS if all exponents were
    equal, which is exactly why they are made different here.
    """
    gemm_only()
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    K = 4
    a = [[0b0100] * K for _ in range(S)]      # 2.0
    b = [[0b0010] * S for _ in range(K)]      # 1.0
    # Bounded but still distinct per row and per column. An earlier version used
    # E_B = c+1, which at S=16 asks for 2^17 * 4 * 2 * 2^12 = 2^32 -- past
    # int32, so the DUT correctly saturated and the TEST was wrong. The values
    # only need to VARY (to defeat a broadcast); they need not grow.
    e_a = [(r % 3) - 1 for r in range(S)]
    e_b = [(c % 3) - 1 for c in range(S)]
    raw = await drive(dut, a, b, e_a, e_b, K)

    for r in range(S):
        for c in range(S):
            got = pe(raw, r, c)
            exact = K * 2.0 * (2.0 ** (e_a[r] + e_b[c]))
            want = exact * (1 << F_BITS)
            tol = max(1.0, abs(want) * 2.0 / (1 << F_BITS))
            assert abs(got - want) <= tol, (
                f"PE({r},{c}): got {got}, want {exact}*2^{F_BITS} "
                f"(E_A={e_a[r]}, E_B={e_b[c]}); diff {got - want}")
