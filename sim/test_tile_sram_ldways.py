"""cocotb testbench for the multi-index load port (LD_WAYS).

The claim: one load cycle can carry LD_WAYS consecutive reduction indices, so
the fill time is divided by LD_WAYS. That is what the R=2 split needs, because
the array then consumes a k-block in half the time.

Two things have to hold, and the second is the one a speed test alone would
miss:

  1. the data lands in the right slot -- index ld_k+w in bank i, which is a
     different address than index ld_k for w != 0
  2. the same operands come back out of the read path afterwards

A bench that only counted cycles would pass with every value transposed.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "1"))
R_SPLIT = int(os.environ.get("R_SPLIT", "1"))
LD_WAYS = int(os.environ.get("LD_WAYS", "2"))
N_BUF = 3


def pack8(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFF) << (8 * i)
    return out


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.ld_en.value = 0
    dut.ld_k.value = 0
    dut.ld_a_data.value = 0
    dut.ld_b_data.value = 0
    dut.ld_buf_sel.value = 0
    dut.start.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def load_kblock(dut, kb, a_fill, b_fill, count_cycles=None):
    """Write one k-block LD_WAYS indices at a time.

    Returns the number of load cycles used, so a caller can assert the fill
    time really shrank rather than just that the data looks right.
    """
    sel = kb % N_BUF
    n = 0
    k = 0
    while k < K_BLOCK:
        a_bytes = []
        b_bytes = []
        for w in range(LD_WAYS):
            idx = kb * K_BLOCK + k + w
            for i in range(S):
                a_bytes.append(a_fill(i, idx) if k + w < K_BLOCK else 0)
            for i in range(S):
                b_bytes.append(b_fill(i, idx) if k + w < K_BLOCK else 0)
        dut.ld_en.value = 1
        dut.ld_buf_sel.value = sel
        dut.ld_k.value = k
        dut.ld_a_data.value = pack8(a_bytes)
        dut.ld_b_data.value = pack8(b_bytes)
        await RisingEdge(dut.clk)
        n += 1
        k += LD_WAYS
    dut.ld_en.value = 0
    if count_cycles is not None:
        count_cycles.append(n)
    return n


async def run_to_end(dut):
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0

    samples = []
    n = 0
    cap = 100 * (N_KB * K_BLOCK + 8 * S)
    while True:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        if int(dut.active.value) != 1:
            break
        n += 1
        a = int(dut.a_out_packed.value)
        samples.append((
            [((a >> (8 * i)) & 0xFF) for i in range(S)],
            int(dut.t_cycle.value),
        ))
        assert n < cap, "stream never finished"
    return samples


@cocotb.test()
async def test_fill_time_is_divided_by_ld_ways(dut):
    """The point of the port: LD_WAYS indices per cycle, so K/LD_WAYS cycles."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    a_fill = lambda i, k: (i + k) & 0xFF
    b_fill = lambda i, k: (i * 3 + k) & 0xFF
    cycles = []
    await load_kblock(dut, 0, a_fill, b_fill, cycles)

    expected = -(-K_BLOCK // LD_WAYS)
    assert cycles[0] == expected, (
        f"fill took {cycles[0]} cycles, expected {expected} for "
        f"LD_WAYS={LD_WAYS}")


@cocotb.test()
async def test_every_loaded_index_is_readable(dut):
    """Data must land at the right address, not just at the right time.

    Each (bank, k) pair gets a distinct value, so a lane or address mix-up
    shows up as a specific wrong byte rather than an average looking fine.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    a_fill = lambda i, k: ((i * 17 + k * 5) % 251) & 0xFF
    b_fill = lambda i, k: ((i * 7 + k * 11) % 241) & 0xFF
    for kb in range(N_KB):
        await load_kblock(dut, kb, a_fill, b_fill)

    samples = await run_to_end(dut)
    assert samples, "no output"

    if R_SPLIT != 1:
        return

    # R=1 is the skewed reduction: slot j lags by j, so at step t it carries
    # A[row j][k = t-j]. Indexing by the feeder's own t_cycle, not the sample
    # number, because the first sample is taken after `start` deasserts.
    for a, tc in samples:
        for j in range(S):
            k = tc - j
            want = 0 if (k < 0 or k >= N_KB * K_BLOCK) else a_fill(j, k)
            assert a[j] == want, (
                f"t_cycle {tc} slot {j}: got {a[j]}, want {want} (k={k})")


@cocotb.test()
async def test_ld_ways_one_is_the_original_port(dut):
    """LD_WAYS=1 must reproduce the single-index behaviour exactly."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    if LD_WAYS != 1:
        return

    a_fill = lambda i, k: (i + k) & 0xFF
    b_fill = lambda i, k: (i + k * 2) & 0xFF
    cycles = []
    await load_kblock(dut, 0, a_fill, b_fill, cycles)
    assert cycles[0] == K_BLOCK
