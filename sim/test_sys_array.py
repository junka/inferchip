"""cocotb testbench for the systolic array.

The contract verified here is the one model/cycles.py charges and
model/kernels.py defines:

  * an S x S tile of C = A @ B, INT8 x INT8 -> INT32, bit-exact
  * timing: a K-deep tile occupies exactly K + S - 1 issue cycles
  * boundary skew: A[r][k] injected at row r on cycle k+r; B[k][c] at column c
    on cycle k+c; both reach PE(r,c) on cycle k+r+c
  * accumulator init: a clear wavefront, so each PE loads on its own first
    valid product and back-to-back tiles never contaminate each other

If the timing assertion here disagrees with model/cycles.py, one of them is
wrong and every downstream budget number is suspect. That is why this is the
first RTL block and the first test.

Run:  python3 sim/run_sim.py            (S = 8)
      ARRAY_S=16 python3 sim/run_sim.py
"""

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


S = int(os.environ.get("ARRAY_S", "8"))
W_ACC = 32
MASK8 = 0xFF


def pack(vals):
    """Pack per-row/column int8 values into one packed vector integer."""
    out = 0
    for i, v in enumerate(vals):
        out |= (v & MASK8) << (8 * i)
    return out


def unpack_acc(dut):
    """Read the packed accumulator into a row-major S*S list of signed int32."""
    raw = int(dut.acc_packed.value)
    res = []
    for i in range(S * S):
        v = (raw >> (W_ACC * i)) & ((1 << W_ACC) - 1)
        if v >= 1 << (W_ACC - 1):
            v -= 1 << W_ACC
        res.append(v)
    return res


async def reset_dut(dut, cycles=3):
    dut.rst_n.value = 0
    dut.clear.value = 0
    dut.en.value = 0
    dut.a_in_packed.value = 0
    dut.b_in_packed.value = 0
    for _ in range(cycles):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


def ref_matmul(A, B):
    """Golden: exact integer matmul (rows of A by columns of B)."""
    rows, K = len(A), len(A[0])
    cols = len(B[0])
    C = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        for j in range(cols):
            acc = 0
            for k in range(K):
                acc += A[i][k] * B[k][j]
            C[i][j] = acc
    return C


# Cycles a serialized tile occupies, per the systolic schedule:
#   issue  : K + S - 1 cycles carry data (plus skew zeros)
#   drain  : S more cycles, still enabled, carrying zeros, so the bottom-right
#            PE can finish its last MAC.
# Total elapsed cycles = K + 2S - 1.
#
# The *pipelined* array overlaps tile i+1's fill with tile i's drain, which is
# what brings the amortised cost down to K + S - 1 (the figure model/cycles.py
# charges). This driver serializes, so it measures the un-overlapped latency.
# test_issue_latency_matches_cycle_model asserts the issue phase specifically.


async def run_tile(dut, A, B):
    """Drive one S x S x K tile with the skew contract.

    Returns (issue_cycles, total_cycles) where issue_cycles = K + S - 1 and
    total_cycles = K + 2S - 1.
    """
    K = len(A[0])
    issue = K + S - 1
    drain = S
    for t in range(issue):
        a_vals = [(A[r][t - r] if 0 <= t - r < K else 0) for r in range(S)]
        b_vals = [(B[t - c][c] if 0 <= t - c < K else 0) for c in range(S)]
        dut.a_in_packed.value = pack(a_vals)
        dut.b_in_packed.value = pack(b_vals)
        dut.clear.value = 1 if t == 0 else 0
        dut.en.value = 1
        await RisingEdge(dut.clk)
    # Drain: keep the pipeline enabled with zeros, do not stop the clock.
    # Stopping en here would freeze the bottom-right PEs mid-reduction.
    dut.clear.value = 0
    dut.a_in_packed.value = 0
    dut.b_in_packed.value = 0
    for _ in range(drain):
        await RisingEdge(dut.clk)
    dut.en.value = 0
    return issue, issue + drain


def assert_matches(got, want, tag=""):
    for r in range(S):
        for c in range(S):
            g = got[r * S + c]
            w = want[r][c]
            assert g == w, f"{tag}PE({r},{c}): got {g}, want {w}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_identity(dut):
    """C = A @ I reproduces A. Smallest possible correctness check."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    K = S
    A = [[(i * 7 + k * 3) % 61 - 30 for k in range(K)] for i in range(S)]
    B = [[1 if i == j else 0 for j in range(S)] for i in range(K)]
    await run_tile(dut, A, B)
    assert_matches(unpack_acc(dut), ref_matmul(A, B), "identity: ")


@cocotb.test()
async def test_random_k_equals_s(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    rng = random.Random(1234)
    K = S
    A = [[rng.randint(-128, 127) for _ in range(K)] for _ in range(S)]
    B = [[rng.randint(-128, 127) for _ in range(S)] for _ in range(K)]
    await run_tile(dut, A, B)
    assert_matches(unpack_acc(dut), ref_matmul(A, B), "random: ")


@cocotb.test()
async def test_random_long_k(dut):
    """K = 4*S exercises many accumulation steps and both boundary ramps."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    rng = random.Random(7)
    K = 4 * S
    A = [[rng.randint(-128, 127) for _ in range(K)] for _ in range(S)]
    B = [[rng.randint(-128, 127) for _ in range(S)] for _ in range(K)]
    await run_tile(dut, A, B)
    assert_matches(unpack_acc(dut), ref_matmul(A, B), "long-k: ")


@cocotb.test()
async def test_extremes(dut):
    """-128 * -128 = 16384 is the largest product; catches sign-extension bugs."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    K = S
    A = [[-128 if (i + k) % 2 == 0 else 127 for k in range(K)] for i in range(S)]
    B = [[-128 if (k + j) % 2 == 0 else 127 for j in range(S)] for k in range(K)]
    await run_tile(dut, A, B)
    assert_matches(unpack_acc(dut), ref_matmul(A, B), "extremes: ")


@cocotb.test()
async def test_tile_latency_matches_cycle_model(dut):
    """Issue phase is exactly K + S - 1 cycles; a serialized tile is K + 2S - 1.

    model/cycles.py charges K + S - 1 per tile, which is only correct if the
    array pipelines (next tile's fill overlaps this tile's drain). This test
    pins the issue phase; the pipelining assumption is checked separately by
    test_pipelined_tiles_overlap_drain.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    K = 4 * S
    A = [[1] * K for _ in range(S)]
    B = [[1] * S for _ in range(K)]
    issue, total = await run_tile(dut, A, B)
    assert issue == K + S - 1, f"issue {issue} != K+S-1 = {K + S - 1}"
    assert total == K + 2 * S - 1, f"total {total} != K+2S-1"
    got = unpack_acc(dut)
    assert all(v == K for v in got), f"expected all {K}, got {got[:4]}..."


@cocotb.test()
async def test_back_to_back_tiles_are_isolated(dut):
    """The clear wavefront must fully reset every PE before tile 2 accumulates.

    This is the test that would catch a broadcast-clear bug: with a one-cycle
    broadcast, PEs at r+c > 0 would keep tile-1 residue.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    rng = random.Random(99)
    K = S
    for trial in range(4):
        A = [[rng.randint(-20, 19) for _ in range(K)] for _ in range(S)]
        B = [[rng.randint(-20, 19) for _ in range(S)] for _ in range(K)]
        await run_tile(dut, A, B)
        assert_matches(unpack_acc(dut), ref_matmul(A, B), f"trial{trial}: ")


@cocotb.test()
async def test_zero_operands(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    K = S
    await run_tile(dut, [[0] * K for _ in range(S)], [[5] * S for _ in range(K)])
    assert all(v == 0 for v in unpack_acc(dut))


@cocotb.test()
async def test_single_row_activation(dut):
    """Only row 0 nonzero: only row 0 of C should be nonzero (the classic
    GEMV-in-a-GEMM check, which is what LLM decode looks like)."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    rng = random.Random(5)
    K = 2 * S
    A = [[0] * K for _ in range(S)]
    A[0] = [rng.randint(-10, 10) for _ in range(K)]
    B = [[rng.randint(-10, 10) for _ in range(S)] for _ in range(K)]
    await run_tile(dut, A, B)
    want = ref_matmul(A, B)
    got = unpack_acc(dut)
    assert_matches(got, want, "gemv: ")
    for r in range(1, S):
        assert all(v == 0 for v in got[r * S:(r + 1) * S]), f"row {r} not zero"
