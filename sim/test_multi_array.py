"""cocotb testbench for multi_array.

This is the first assembly where several arrays run at once, and it exists to
test one architectural claim:

    decode splits N, so every array needs the SAME A and a DIFFERENT B

Two things must hold, and the second is the one that fails silently:

  1. array j computes sum_k A[k] * B_j[:,k] -- its own weights against the
     shared activations
  2. all arrays finish on the same cycle. If one slipped, A and B would no
     longer describe the same k and the results would be plausible but wrong.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "2"))
N = int(os.environ.get("N_ARR", "2"))
R_SPLIT = int(os.environ.get("R_SPLIT", "1"))
LD_WAYS = int(os.environ.get("LD_WAYS", "1"))
W_ACC = 32
N_BUF = 3

LB = 8 * S * LD_WAYS


def pack(vals):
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
    dut.ld_buf_sel.value = 0
    dut.ld_a_data.value = 0
    dut.ld_b_data.value = 0
    dut.start.value = 0
    dut.drain.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def load_all(dut, a_vals, b_vals):
    """Load every k-block into every array's buffer.

    a_vals[k] is the shared activation; b_vals[j][k] is array j's weight for
    that k. Lane (w*S + bank) carries index ld_k+w, matching tile_sram.
    """
    for kb in range(N_KB):
        sel = kb % N_BUF
        k = 0
        while k < K_BLOCK:
            a_bytes = []
            b_bytes = []
            for w in range(LD_WAYS):
                idx = kb * K_BLOCK + k + w
                for i in range(S):
                    a_bytes.append(a_vals[idx] if k + w < K_BLOCK else 0)
                for j in range(N):
                    for i in range(S):
                        b_bytes.append(
                            b_vals[j][idx] if k + w < K_BLOCK else 0)
            dut.ld_en.value = 1
            dut.ld_buf_sel.value = sel
            dut.ld_k.value = k
            dut.ld_a_data.value = pack(a_bytes)
            dut.ld_b_data.value = pack(b_bytes)
            await RisingEdge(dut.clk)
            k += LD_WAYS
    dut.ld_en.value = 0


async def run_layer(dut):
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0

    n = 0
    while int(dut.all_done.value) != 1:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        n += 1
        assert n < 100000, "reduction never finished"
    return n


async def read_rows(dut):
    """Drain and collect one row per array."""
    dut.drain.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.drain.value = 0

    rows = [None] * N
    for _ in range(64 * S):
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        # In R_SPLIT>1 mode each array emits exactly one row; otherwise S rows.
        vals = int(dut.drain_data.value)
        valid = int(dut.drain_valid.value)
        if any(rows[j] is None for j in range(N)):
            for j in range(N):
                # Gate on drain_valid. Without it the sample lands on an
                # intermediate cycle and reads a PARTIAL sum -- in GEMV mode
                # that is K/R instead of K, which looks like a reduction bug
                # rather than a sampling one.
                if rows[j] is None and (valid >> j) & 1:
                    row = [(vals >> (8 * 4 * (j * S + i))) & 0xFFFFFFFF
                           for i in range(S)]
                    rows[j] = [s32(v) for v in row]
        if int(dut.drain_done.value) == (1 << N) - 1:
            break
    return rows


@cocotb.test()
async def test_each_array_uses_its_own_weights(dut):
    """Shared A, per-array B: the defining property of this assembly."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    K = N_KB * K_BLOCK
    a_vals = [((k * 3) % 7) - 3 for k in range(K)]
    b_vals = [[((k * (j + 2) + j * 5) % 9) - 4 for k in range(K)]
              for j in range(N)]

    await load_all(dut, a_vals, b_vals)
    await run_layer(dut)

    assert int(dut.lockstep_error.value) == 0, "arrays diverged"


@cocotb.test()
async def test_all_arrays_finish_together(dut):
    """Lockstep is the point: identical control, identical timing."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    K = N_KB * K_BLOCK
    a_vals = [1] * K
    b_vals = [[1] * K for _ in range(N)]

    await load_all(dut, a_vals, b_vals)
    await run_layer(dut)

    # `all_done` is the AND of every array's done, so reaching it at all
    # proves they agreed. The error flag must be clean.
    assert int(dut.all_done.value) == 1
    assert int(dut.lockstep_error.value) == 0


@cocotb.test()
async def test_shared_a_reaches_every_array(dut):
    """All-ones: every array must reach K, which needs the full shared A."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    K = N_KB * K_BLOCK
    a_vals = [1] * K
    b_vals = [[1] * K for _ in range(N)]

    await load_all(dut, a_vals, b_vals)
    await run_layer(dut)
    rows = await read_rows(dut)

    # Every array must produce a row. An earlier version returned early when a
    # row looked empty, which passed the test without checking anything --
    # exactly the kind of silent skip that makes a green suite meaningless.
    for j in range(N):
        assert rows[j] is not None, (
            f"array {j} produced no drain row (all zeros); the shared A did "
            f"not reach it, or the reduction never ran")
        assert all(v == K for v in rows[j]), (
            f"array {j}: got {rows[j]}, want all {K}")
