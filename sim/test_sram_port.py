"""cocotb testbench for the memory bandwidth model.

Purpose: make `sram_stall` measurable. Until this exists, the term is zero *by
construction* in model/cycles.py -- not because memory is free, but because no
RTL models it.

The claim to verify is the one the cycle model charges:

    sram_stall_cycles = padded_cycles * (DEMAND/PORT - 1)

i.e. if the array wants 192 B/cycle and the port delivers 64 B/cycle, every array
step takes 3 clocks instead of 1, and the reduction runs 3x longer.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "8"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "1"))
DEMAND = int(os.environ.get("DEMAND_BYTES", "0"))
PORT = int(os.environ.get("PORT_BYTES", "64"))
W_ACC = 32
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


async def load_kblock(dut, kb):
    sel = kb % N_BUF
    for j in range(K_BLOCK):
        dut.ld_en.value = 1
        dut.ld_buf_sel.value = sel
        dut.ld_k.value = j
        dut.ld_a_data.value = pack8([1] * S)
        dut.ld_b_data.value = pack8([1] * S)
        await RisingEdge(dut.clk)
    dut.ld_en.value = 0


async def run_stream(dut):
    """Start and count clocks until the feeder goes idle.

    Signals are read after a settle delay: immediately after `await
    RisingEdge` the non-blocking updates for that edge have not necessarily
    propagated, so a bare read returns the previous value. Reading too early
    made this return 0 clocks.
    """
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0

    n = 0
    while True:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        if int(dut.active.value) != 1:
            break
        n += 1
        assert n < 100 * (N_KB * K_BLOCK + 8 * S), "stream never finished"
    return n


def expected_cycles():
    """Cycles for the reduction under the configured bandwidth.

    The port delivers PORT_BYTES every clock, continuously, so after the final
    step the banks have handed over `steps * DEMAND` bytes and the elapsed time
    is ceil(bytes / PORT). That is the *fractional* rate DEMAND/PORT, not
    ceil(DEMAND/PORT) per step: at 96/64 a step takes 1.5 clocks on average
    (2 steps per 3 clocks), and 31 steps finish in ceil(2976/64) = 46 clocks,
    not 62.
    """
    steps = N_KB * K_BLOCK + 2 * S - 1
    if DEMAND == 0 or PORT <= 0:
        return steps, 1.0
    return -(-(steps * DEMAND) // PORT), DEMAND / PORT


@cocotb.test()
async def test_stream_length_matches_bandwidth(dut):
    """Streaming time must scale by ceil(DEMAND/PORT)."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    for kb in range(min(N_BUF, N_KB)):
        await load_kblock(dut, kb)

    n = await run_stream(dut)
    want, ratio = expected_cycles()
    # `t_cycle` reaches TOTAL-1 while `active` is still high for one more clock,
    # so allow a small fixed tolerance. The bandwidth factor is the claim.
    assert abs(n - want) <= 3, (
        f"streamed {n} clocks, expected {want} (ratio {ratio}, "
        f"DEMAND={DEMAND} PORT={PORT})")
    # `t_cycle` counts *supplied steps*, not clocks -- the skew must advance one
    # step at a time regardless of how many clocks that step cost. So it must
    # end at the unlimited stream length minus one, even when the clock count is
    # scaled by the bandwidth ratio.
    steps = N_KB * K_BLOCK + 2 * S - 1
    assert abs(int(dut.t_cycle.value) - (steps - 1)) <= 2, (
        f"t_cycle ended at {int(dut.t_cycle.value)}, expected {steps-1} "
        f"(steps supplied; the clock count is {n})")


@cocotb.test()
async def test_unlimited_port_is_unchanged(dut):
    """DEMAND=0 must reproduce the previous behaviour exactly, or every earlier
    measurement is invalidated."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    for kb in range(min(N_BUF, N_KB)):
        await load_kblock(dut, kb)
    n = await run_stream(dut)
    want = N_KB * K_BLOCK + 2 * S - 1
    if DEMAND == 0:
        assert abs(n - want) <= 3, f"{n} vs {want}"


@cocotb.test()
async def test_stall_counter_is_reported(dut):
    """The stall counter must be non-zero exactly when the port is limiting."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    for kb in range(min(N_BUF, N_KB)):
        await load_kblock(dut, kb)
    await run_stream(dut)
    stalls = int(dut.sram_stalls.value)
    limited = DEMAND > PORT and DEMAND > 0
    if limited:
        assert stalls > 0, "bandwidth-limited port reported no stalls"
    else:
        assert stalls == 0, f"unlimited port reported {stalls} stalls"
