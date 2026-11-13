"""cocotb testbench for gemv_reduce.

The claim: R partial-sum rows in, one summed row out, and R=1 is a
pass-through.

This is the block that makes the GEMV split usable, so it has to be exactly
right -- an off-by-one in the reduce either double-counts a k-chunk or drops
one, and the result is subtly wrong rather than obviously broken.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "8"))
W_ACC = 32
R = int(os.environ.get("R_SPLIT", "2"))


def pack(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFFFFFFFF) << (32 * i)
    return out


def unpack(val):
    return [(val >> (32 * i)) & 0xFFFFFFFF for i in range(S)]


def to_signed32(x):
    return x - (1 << 32) if x >= (1 << 31) else x


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.in_row.value = 0
    dut.in_data.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def send_rows(dut, rows):
    """Drive R partial rows and collect any output emitted along the way.

    R=1 is a pass-through, so its single output row appears on the cycle after
    its single input row -- i.e. *during* this loop, not after it. A first
    version deasserted `in_valid` and then looked for the output, which missed
    the pulse entirely and reported "no reduced row was emitted" for a block
    that was working. Collecting inside the loop covers both R=1 and R>1.
    """
    seen = []
    for r, row in enumerate(rows):
        dut.in_valid.value = 1
        dut.in_row.value = r
        dut.in_data.value = pack(row)
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        if int(dut.out_valid.value) == 1:
            seen.append([to_signed32(v) for v in unpack(int(dut.out_data.value))])
    dut.in_valid.value = 0
    return seen


async def collect_output(dut, cycles):
    """Watch for further output rows after the inputs stop."""
    for _ in range(cycles):
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        if int(dut.out_valid.value) == 1:
            return [to_signed32(v) for v in unpack(int(dut.out_data.value))]
    return None


@cocotb.test()
async def test_reduces_partial_rows(dut):
    """The sum of R partial rows must come out, column by column."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    # Distinct values per row and column so a swapped row is visible.
    rows = [[(r + 1) * 100 + c for c in range(S)] for r in range(R)]
    seen = await send_rows(dut, rows)
    if not seen:
        got = await collect_output(dut, 4 * R + 8)
        assert got is not None, "no reduced row was emitted"
        seen = [got]

    want = [sum(rows[r][c] for r in range(R)) for c in range(S)]
    assert seen[0] == want, f"got {seen[0]}, want {want}"


@cocotb.test()
async def test_done_pulses_once(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    rows = [[r + c for c in range(S)] for r in range(R)]
    emitted = await send_rows(dut, rows)

    pulses = len(emitted)
    for _ in range(4 * R + 8):
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        if int(dut.done_r.value) == 1:
            pulses += 1
    assert pulses == 1, f"done pulsed {pulses} times, expected 1"


@cocotb.test()
async def test_negative_values(dut):
    """Accumulators are signed; the reduce must not wrap them unsigned."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    rows = [[-50 * (r + 1) + c for c in range(S)] for r in range(R)]
    # pack() masks to 32 bits, which is the two's complement representation
    seen = await send_rows(dut, [[v & 0xFFFFFFFF for v in row] for row in rows])
    if not seen:
        got = await collect_output(dut, 4 * R + 8)
        assert got is not None, "no reduced row was emitted"
        seen = [got]

    want = [sum(rows[r][c] for r in range(R)) for c in range(S)]
    assert seen[0] == want, f"got {seen[0]}, want {want}"


@cocotb.test()
async def test_back_to_back_sets(dut):
    """Two consecutive R-row sets must produce two correct rows."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    set_a = [[(r + 1) * 10 + c for c in range(S)] for r in range(R)]
    set_b = [[(r + 1) * 1000 + c for c in range(S)] for r in range(R)]

    outs = []
    for rows, want in (
        (set_a, [sum(set_a[r][c] for r in range(R)) for c in range(S)]),
        (set_b, [sum(set_b[r][c] for r in range(R)) for c in range(S)]),
    ):
        emitted = await send_rows(dut, rows)
        got = emitted[0] if emitted else await collect_output(dut, 4 * R + 8)
        outs.append((got, want))

    for got, want in outs:
        assert got == want, f"got {got}, want {want}"
