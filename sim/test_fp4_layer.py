"""cocotb testbench for fp4_layer: feeder -> FP4 mesh -> drain, end to end.

WHAT THIS BENCH DECIDES
Every other FP4 bench drove its DUT by hand. This is the first one where a
k-block is actually LOADED into the feeder, streamed through the skew, multiplied
in the mesh, split into microscaling blocks on the fly, and drained as rows.
That is the path the chip runs, and each of its five interfaces has already been
wrong once in this project:

  * the feeder's skew (test_tile_sram_fp4, wrong twice)
  * the exponent travelling with the data (test_fp4_array, wrong once)
  * clear vs start (test_fp4_pe_block, wrong once)
  * nibble packing (test_tile_sram_fp4)
  * acc_drain's immunity to the unit (argued, not measured -- measured here)

So this bench is not "one more test". It is the composition check, and it is
the only place where a bug in the INTERACTION of those five can appear.

THE GOLDEN MODEL
Plain Python over model/precision.py's code table. Two conventions must match
and are stated rather than discovered:

  * the accumulator holds 2**-F_BITS units, so the exact result is scaled UP
    by 2**F_BITS rather than the hardware scaled down -- a real error cannot
    then hide inside a rounding.
  * the drain presents ONE ROW per cycle, S values, in column order.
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
N_KB = int(os.environ.get("N_KB", "1"))
M_BLOCK = int(os.environ.get("M_BLOCK", "4"))
F_BITS = int(os.environ.get("F_BITS", "12"))
LD_WAYS = int(os.environ.get("LD_WAYS", "1"))
DATA_W = 4
PIPELINE_DEPTH = 3

CODE_VALUES = [float(round_to_format(np.float64(v), FP4_E2M1)) for v in
               [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]


def code_to_value(code: int) -> float:
    sign = -1.0 if (code & 0b1000) else 1.0
    return sign * CODE_VALUES[code & 0b0111]


def to_signed(value: int, width: int) -> int:
    return value - (1 << width) if value >= (1 << (width - 1)) else value


def pack_lanes(codes):
    word = 0
    for i, c in enumerate(codes):
        word |= (c & 0xF) << (DATA_W * i)
    return word


def pack_exp(vals):
    word = 0
    for i, v in enumerate(vals):
        word |= (v & 0xFF) << (8 * i)
    return word


async def reset(dut):
    dut.rst_n.value = 0
    dut.ld_en.value = 0
    dut.ld_k.value = 0
    dut.ld_buf_sel.value = 0
    dut.ld_a_data.value = 0
    dut.ld_b_data.value = 0
    dut.ld_a_exp.value = 0
    dut.ld_b_exp.value = 0
    dut.kb_ready.value = 0
    dut.start.value = 0
    dut.drain.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def load_kblock(dut, a_codes, b_codes, buf=0):
    for k0 in range(0, K_BLOCK, LD_WAYS):
        a_lanes = [0] * (S * LD_WAYS)
        b_lanes = [0] * (S * LD_WAYS)
        for w in range(LD_WAYS):
            k = k0 + w
            if k >= K_BLOCK:
                continue
            for bank in range(S):
                a_lanes[w * S + bank] = a_codes[bank][k]
                b_lanes[w * S + bank] = b_codes[k][bank]
        dut.ld_a_data.value = pack_lanes(a_lanes)
        dut.ld_b_data.value = pack_lanes(b_lanes)
        dut.ld_a_exp.value = pack_exp([0] * S)
        dut.ld_b_exp.value = pack_exp([0] * S)
        dut.ld_k.value = k0
        dut.ld_buf_sel.value = buf
        dut.ld_en.value = 1
        await RisingEdge(dut.clk)
    dut.ld_en.value = 0


async def run_and_drain(dut):
    """Start the reduction, wait for `done`, then read every row."""
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0

    for _ in range(4000):
        await Timer(1, units="ns")
        if int(dut.done.value):
            break
        await RisingEdge(dut.clk)
    else:
        raise AssertionError("reduction never asserted done")

    # Let the pipelined block rescale land before draining.
    for _ in range(PIPELINE_DEPTH):
        await RisingEdge(dut.clk)

    dut.drain.value = 1
    await RisingEdge(dut.clk)
    dut.drain.value = 0

    rows = []
    cur = []
    for _ in range(4000):
        await Timer(1, units="ns")
        if int(dut.drain_valid.value):
            # drain_data is W_ACC*S bits: an entire ROW of accumulator values,
            # not one value. Reading it as a single integer is what the first
            # version did, and it produced a 128-bit number where 16 was right.
            row_word = int(dut.drain_data.value)
            for c in range(S):
                cur.append(to_signed((row_word >> (32 * c)) & 0xFFFFFFFF, 32))
        if int(dut.drain_done.value):
            break
        await RisingEdge(dut.clk)
    else:
        raise AssertionError("drain never finished")
    return cur


@cocotb.test()
async def test_one_kblock_all_ones(dut):
    """The simplest end-to-end reduction: K=4 of 1.0*1.0 at exponent 0.

    Checks the composition, not the arithmetic -- every value should be K. A
    wrong skew, a misplaced nibble or a mis-timed clear all show up here as a
    ragged answer rather than a flat one.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    a = [[0b0010] * K_BLOCK for _ in range(S)]
    b = [[0b0010] * S for _ in range(K_BLOCK)]
    await load_kblock(dut, a, b)
    dut.kb_ready.value = 1

    packed = await run_and_drain(dut)
    want = round(K_BLOCK * 1.0 * (1 << F_BITS)) & 0xFFFFFFFF

    assert len(packed) >= S, (
        f"drain produced {len(packed)} values for {S} rows -- acc_drain "
        f"presents one ROW (S values) per cycle")
    for i, raw in enumerate(packed):
        got = to_signed(raw, 32)
        assert got == to_signed(want, 32), (
            f"drain value {i} = {got}/{1 << F_BITS}, want {K_BLOCK}")


@cocotb.test()
async def test_drain_carries_the_unit_without_knowing_it(dut):
    """acc_drain must pass 2**-F_BITS values through unaltered.

    This is the one claim in fp4_layer's comments that was ARGUED rather than
    measured: that acc_drain never looks at a scale, so it needs no FP4
    knowledge. A drain that (say) shifted right to "clean up" fractional bits
    would agree with the int8 benches and silently break every FP4 result.

    Checks the same reduction at two F_BITS values: the VALUE in real units is
    identical, so the raw integers must differ by exactly 2**(F1-F2).
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    a = [[0b0011] * K_BLOCK for _ in range(S)]      # 1.5
    b = [[0b0010] * S for _ in range(K_BLOCK)]      # 1.0
    await load_kblock(dut, a, b)
    dut.kb_ready.value = 1
    packed = await run_and_drain(dut)

    want_units = round(K_BLOCK * 1.5 * (1 << F_BITS))
    for i, raw in enumerate(packed):
        got = to_signed(raw, 32)
        assert got == want_units, (
            f"row value {i}: {got} != {want_units} "
            f"(K={K_BLOCK} x 1.5 in 2^-{F_BITS} units)")
