"""cocotb testbench for tile_sram at DATA_W=4: the FP4 feeder port.

WHAT THIS BENCH DECIDES
Every existing bench runs DATA_W=8 (int8), and after adding the parameter all
of them still pass -- so the refactor did not change the int8 path. This bench
covers the path those benches CANNOT see: a word holding 2*LD_WAYS four-bit
codes instead of LD_WAYS bytes.

Two things could go wrong in a way int8 tests never catch:

1. WORD PACKING. `WORD_W = DATA_W*LD_WAYS` and `bpos = addr & (LD_WAYS-1)`
   were written for bytes. At DATA_W=4 a word holds twice as many codes, so an
   address that is not word-aligned must select the right NIBBLE. WDEPTH does
   NOT change with element width -- only each word gets narrower.

2. CODE FIDELITY. e2m1 is sign-magnitude, so all 16 codes must come back
   bit-identical. A path that treated the lane as an integer still looks fine
   on magnitudes and is wrong on 1000 (-0.0) and every negative code -- exactly
   what a magnitude-only test misses.
"""

import os
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CLK_NS = 4
S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
LD_WAYS = int(os.environ.get("LD_WAYS", "2"))
DATA_W = int(os.environ.get("DATA_W", "4"))
MASK = (1 << DATA_W) - 1


async def reset(dut):
    dut.rst_n.value = 0
    dut.ld_en.value = 0
    dut.ld_k.value = 0
    dut.ld_buf_sel.value = 0
    dut.start.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


def pack_lanes(codes):
    word = 0
    for i, c in enumerate(codes):
        word |= (c & MASK) << (DATA_W * i)
    return word


async def load_block(dut, a_codes, b_codes, buf=0):
    """Load one k-block, LD_WAYS indices per cycle.

    Lane (w*S + bank) carries index ld_k+w for that bank -- the module's
    layout, so LD_WAYS=1 degenerates to lane == bank.
    """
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
        dut.ld_k.value = k0
        dut.ld_buf_sel.value = buf
        dut.ld_en.value = 1
        await RisingEdge(dut.clk)
    dut.ld_en.value = 0


async def start_run(dut):
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0


@cocotb.test()
async def test_all_16_codes_round_trip(dut):
    """Every e2m1 code survives storage and comes back bit-identical.

    A sign-magnitude fidelity bug shows up as one wrong code among the eight
    negatives, which a magnitude-only test would miss.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    codes = [(k % 16) for k in range(K_BLOCK)]
    a_codes = [codes[:] for _ in range(S)]
    b_codes = [[0] * S for _ in range(K_BLOCK)]
    await load_block(dut, a_codes, b_codes)
    await start_run(dut)

    # Row 0 is never skewed, so it reads index t directly; every code must
    # appear there exactly once, in order.
    seen = []
    for t in range(K_BLOCK):
        await Timer(1, units="ns")
        a_word = int(dut.a_out_packed.value)
        seen.append(a_word & MASK)
        await RisingEdge(dut.clk)

    assert seen == codes, (
        "A row 0 did not reproduce the stored codes:\n"
        f"  got  {seen}\n  want {codes}")


@cocotb.test()
async def test_nibble_position_within_word(dut):
    """k and k+1 land in different nibbles of one word; order must hold.

    LD_WAYS=2 packs them into 8 bits. Reading k must give the low nibble and
    k+1 the high one. Swapping them is invisible on uniform data and is exactly
    what a byte-oriented `bpos` would do.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    a_codes = [[(k * 3 + bank) % 16 for k in range(K_BLOCK)]
               for bank in range(S)]
    b_codes = [[0] * S for _ in range(K_BLOCK)]
    await load_block(dut, a_codes, b_codes)
    await start_run(dut)

    # SYSTOLIC SKEW: at step t, row j reads index t-j (and emits 0 for t<j).
    # Checking row j against a_codes[j][t] instead is the mistake this comment
    # exists to stop -- it fails at t=0 for every row but the first, which is
    # exactly what the first version of this bench did.
    for t in range(K_BLOCK):
        await Timer(1, units="ns")
        a_word = int(dut.a_out_packed.value)
        for bank in range(S):
            idx = t - bank
            got = (a_word >> (DATA_W * bank)) & MASK
            want = a_codes[bank][idx] if idx >= 0 else 0
            hint = ""
            if idx >= 1 and got == a_codes[bank][idx - 1]:
                hint = "  (the neighbouring k -- nibble swapped?)"
            assert got == want, (
                f"t={t} row={bank}: got {got:04b}, want {want:04b}{hint}")
        await RisingEdge(dut.clk)


@cocotb.test()
async def test_b_lanes_are_columns_not_rows(dut):
    """B[k][c] must arrive at lane c, one lane per array column.

    B is transposed relative to A's storage, so a lane-order mistake here
    produces a transposed result that looks plausible on symmetric data. The
    codes are chosen so no two columns share a value.
    """
    cocotb.start_soon(Clock(dut.clk, CLK_NS, units="ns").start())
    await reset(dut)

    a_codes = [[0] * K_BLOCK for _ in range(S)]
    b_codes = [[(c + 1) % 16 for c in range(S)] for _ in range(K_BLOCK)]
    await load_block(dut, a_codes, b_codes)
    await start_run(dut)

    # THE FEEDER APPLIES THE SKEW TO BOTH OPERANDS. Lane j of BOTH outputs
    # carries reduction index gk-j -- see the GEMM read path in tile_sram.sv,
    # where `addr = addr_idx - j` is shared by a_val and b_val. So the array
    # receives an already-aligned diagonal and needs no skew of its own.
    #
    # The first version of this bench checked column c against b_codes[t][c]
    # and failed at t=0 for every c >= 1. That is the same off-by-the-skew
    # mistake this file already made once for A, which is worth noting: the
    # skew is easy to forget precisely because the module APPLIES it rather
    # than passing it through.
    for t in range(K_BLOCK):
        await Timer(1, units="ns")
        b_word = int(dut.b_out_packed.value)
        for c in range(S):
            idx = t - c
            got = (b_word >> (DATA_W * c)) & MASK
            want = b_codes[idx][c] if idx >= 0 else 0
            assert got == want, (
                f"t={t} col={c}: got {got:04b}, want {want:04b}")
        await RisingEdge(dut.clk)
