"""cocotb testbench for array_layer in GEMV mode (R_SPLIT > 1).

The end-to-end claim: splitting K across R rows produces the SAME reduction
result as the classic skewed pass, in roughly 1/R of the cycles.

Both halves matter. A wrong result in R/R time is worthless, and a correct
result at R=1 speed is the bug this whole exercise exists to remove -- so the
timing assertion is as important as the numeric one.

Result format in GEMV mode: ONE row of S values, not S rows. The array's
rows 0..R-1 hold partial sums and gemv_reduce combines them.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "2"))
R_SPLIT = int(os.environ.get("R_SPLIT", "2"))
W_ACC = 32
N_BUF = 3


def pack8(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFF) << (8 * i)
    return out


def s32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.ld_en.value = 0
    dut.ld_k.value = 0
    dut.ld_a_data.value = 0
    dut.ld_b_data.value = 0
    dut.ld_buf_sel.value = 0
    dut.start.value = 0
    dut.drain.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def run_reduction(dut, a_vals, b_vals, cyclestop=200000):
    """Load, stream, and return the number of cycles the reduction took.

    `a_vals[r][k]` and `b_vals[c][k]` are the operands; the expected result is
    sum_k a_vals[0][k]*b_vals[c][k] for each column c -- one output row, since
    m=1.
    """
    # Load every k-block up front -- this bench does not refill mid-stream.
    for kb in range(N_KB):
        sel = kb % N_BUF
        for k in range(K_BLOCK):
            dut.ld_en.value = 1
            dut.ld_buf_sel.value = sel
            dut.ld_k.value = k
            dut.ld_a_data.value = pack8(
                [a_vals[i][kb * K_BLOCK + k] for i in range(S)])
            dut.ld_b_data.value = pack8(
                [b_vals[i][kb * K_BLOCK + k] for i in range(S)])
            await RisingEdge(dut.clk)
        dut.ld_en.value = 0

    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0

    n = 0
    while int(dut.busy.value) == 1:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        n += 1
        assert n < cyclestop, "reduction never finished"
    return n


async def read_result_row(dut):
    """Pulse drain and collect the single result row (GEMV mode)."""
    dut.drain.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.drain.value = 0

    row = None
    for _ in range(64):
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        if int(dut.drain_valid.value) == 1:
            v = int(dut.drain_data.value)
            row = [s32((v >> (32 * i)) & 0xFFFFFFFF) for i in range(S)]
        if int(dut.drain_done.value) == 1:
            break
    return row


@cocotb.test()
async def test_gemv_matches_reference(dut):
    """The split reduction must equal sum_k A[k]*B[k][c] exactly."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    if R_SPLIT == 1:
        return

    K = N_KB * K_BLOCK
    # Small signed values so int32 cannot overflow.
    a_vals = [[((k * 3 + i) % 7) - 3 for k in range(K)] for i in range(S)]
    b_vals = [[((k * 5 + c) % 9) - 4 for k in range(K)] for c in range(S)]

    await run_reduction(dut, a_vals, b_vals)
    row = await read_result_row(dut)
    assert row is not None, "no result row emitted"

    # GEMV computes a 1 x S output: column c = sum_k a_vals[0][k]*b_vals[c][k]
    # because only row 0 carries the activation in a GEMV.
    want = [sum(a_vals[0][k] * b_vals[c][k] for k in range(K)) for c in range(S)]
    assert row == want, f"got {row}, want {want}"


@cocotb.test()
async def test_gemv_stream_is_shorter_than_gemm(dut):
    """The point of the exercise: R-way split must cut the stream length.

    Measured against the analytic GEMM length for the same shape, not against
    another RTL run -- the GEMM path is already verified by
    test_array_layer, and comparing two simulations would double the build
    for one number.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    if R_SPLIT == 1:
        return

    K = N_KB * K_BLOCK
    a_vals = [[1] * K for _ in range(S)]
    b_vals = [[1] * K for _ in range(S)]

    n = await run_reduction(dut, a_vals, b_vals)
    gemv_len = K // R_SPLIT + 2 * S - 1
    gemm_len = K + 2 * S - 1

    assert abs(n - gemv_len) <= 3, (
        f"streamed {n} cycles, expected {gemv_len} for R={R_SPLIT}")
    assert n < gemm_len, (
        f"R={R_SPLIT} took {n} cycles, no better than GEMM's {gemm_len}")


@cocotb.test()
async def test_all_ones_gives_k(dut):
    """All-ones operands: each output must equal K -- the arm's-length check.

    If a segment's k-chunk were dropped or double-counted, this comes out as
    K*(something/R) instead of K, which is a much louder failure than a
    plausible-looking wrong sum.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    if R_SPLIT == 1:
        return

    K = N_KB * K_BLOCK
    a_vals = [[1] * K for _ in range(S)]
    b_vals = [[1] * K for _ in range(S)]

    await run_reduction(dut, a_vals, b_vals)
    row = await read_result_row(dut)
    assert row is not None, "no result row emitted"
    assert all(v == K for v in row), f"got {row}, want all {K}"
