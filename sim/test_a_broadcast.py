"""cocotb testbench for a_broadcast.

The block is logically a net, so most of what it does is a contract rather than
computation. These tests are about the contract:

  * every consumer sees byte-identical data on the same cycle
  * `in_ready` is the AND of live consumers, so one slow array stalls them all
  * a masked-off consumer never blocks the rest
  * disagreement is counted, not silently tolerated
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
N = int(os.environ.get("N_ARR", "4"))
LANES = int(os.environ.get("LD_WAYS", "1"))
W = 8 * S * LANES


def pack(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFF) << (8 * i)
    return out


def unpack(val, n):
    return [((val >> (8 * i)) & 0xFF) for i in range(n)]


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.in_data.value = 0
    dut.mask.value = (1 << N) - 1
    dut.out_ready.value = (1 << N) - 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


@cocotb.test()
async def test_all_consumers_see_identical_data(dut):
    """The whole point: one fetch, N identical copies, same cycle."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    payload = [(i * 37 + 11) & 0xFF for i in range(S * LANES)]
    dut.in_valid.value = 1
    dut.in_data.value = pack(payload)
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    assert int(dut.in_ready.value) == 1
    full = int(dut.out_data.value)
    for i in range(N):
        chunk = (full >> (W * i)) & ((1 << W) - 1)
        assert unpack(chunk, S * LANES) == payload, f"consumer {i} differs"
        assert (int(dut.out_valid.value) >> i) & 1 == 1


@cocotb.test()
async def test_one_slow_consumer_stalls_everyone(dut):
    """Lockstep: A[k] must reach every array on the same cycle.

    If one consumer could advance while another stalled, its k index would no
    longer match the broadcast A and products would be computed from mismatched
    operands.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    dut.out_ready.value = (1 << N) - 1
    await Timer(1, unit="ns")
    assert int(dut.in_ready.value) == 1

    # Drop readiness on a single consumer.
    dut.out_ready.value = ((1 << N) - 1) ^ 1
    await Timer(1, unit="ns")
    assert int(dut.in_ready.value) == 0, "one slow consumer must stall the bus"

    # Restore it.
    dut.out_ready.value = (1 << N) - 1
    await Timer(1, unit="ns")
    assert int(dut.in_ready.value) == 1


@cocotb.test()
async def test_masked_consumer_cannot_stall_the_bus(dut):
    """A port that is switched off must not participate in the ready AND."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    if N < 2:
        return

    # Mask off consumer 0, then hold it permanently unready.
    dut.mask.value = ((1 << N) - 1) ^ 1
    dut.out_ready.value = 0
    await Timer(1, unit="ns")
    assert int(dut.in_ready.value) == 0, "live consumers all stalled -> not ready"

    dut.out_ready.value = ((1 << N) - 1) ^ 1   # all live ones ready
    await Timer(1, unit="ns")
    assert int(dut.in_ready.value) == 1, (
        "the masked consumer must be excluded from the AND")


@cocotb.test()
async def test_masked_consumer_emits_no_valid(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    dut.mask.value = ((1 << N) - 1) ^ 1
    dut.in_valid.value = 1
    dut.in_data.value = pack([1] * (S * LANES))
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    assert (int(dut.out_valid.value) & 1) == 0, "masked consumer asserted valid"
    for i in range(1, N):
        assert (int(dut.out_valid.value) >> i) & 1 == 1


@cocotb.test()
async def test_skew_is_counted_not_ignored(dut):
    """Disagreement must be observable, because it corrupts results silently."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    if N < 2:
        return

    # Consumer 0 ready, consumer 1 not, while data is valid: a skew cycle.
    dut.in_valid.value = 1
    dut.in_data.value = pack([3] * (S * LANES))
    dut.out_ready.value = ((1 << N) - 1) ^ 0b10
    for _ in range(3):
        await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    assert int(dut.skew_events.value) > 0, "skew went unreported"


@cocotb.test()
async def test_no_skew_when_everyone_agrees(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    dut.in_valid.value = 1
    dut.in_data.value = pack([5] * (S * LANES))
    dut.out_ready.value = (1 << N) - 1
    for _ in range(5):
        await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    assert int(dut.skew_events.value) == 0, "false skew reported"
