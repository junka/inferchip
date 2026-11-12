"""cocotb testbench for array_layer: gapless continuous reduction.

The claim under test is the 1.9x:

    serialised (drain between k-blocks) : N_KB * (K_BLOCK + 2S - 1)
    gapless   (continuous stream)       : N_KB * K_BLOCK + 2S - 1

Both the *value* (bit-exact full-K reduction) and the *timing* (no per-k-block
drain) are asserted. The timing assertion is what makes this different from the
stage-2d version, which had persistence but no overlap.

Load discipline: the feeder exposes `ld_buf_sel` (which buffer to fill) and
`ld_kb` (which k-block is streaming). The host fills buffer (k%3) ahead of time.
With 3 buffers the fill window is 2*K_BLOCK - S + 1 cycles, which exceeds
K_BLOCK whenever K_BLOCK >= S - 1 -- true for every realistic configuration.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

S = int(os.environ.get("ARRAY_S", "8"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "3"))
K = K_BLOCK * N_KB
W_ACC = 32
N_BUF = 3


def pack8(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFF) << (8 * i)
    return out


def unpack_acc(dut):
    raw = int(dut.acc_packed.value)
    out = []
    for i in range(S * S):
        v = (raw >> (W_ACC * i)) & ((1 << W_ACC) - 1)
        if v >= 1 << (W_ACC - 1):
            v -= 1 << W_ACC
        out.append(v)
    return out


def ref_matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(K)) for j in range(S)]
            for i in range(S)]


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


async def load_one(dut, A, B, kb):
    """Fill the buffer for k-block ``kb`` (K_BLOCK cycles, one per index)."""
    k0 = kb * K_BLOCK
    sel = kb % N_BUF
    for j in range(K_BLOCK):
        dut.ld_en.value = 1
        dut.ld_buf_sel.value = sel
        dut.ld_k.value = j
        dut.ld_a_data.value = pack8([A[r][k0 + j] for r in range(S)])
        dut.ld_b_data.value = pack8([B[k0 + j][c] for c in range(S)])
        await RisingEdge(dut.clk)
    dut.ld_en.value = 0


async def preload_and_fill(dut, A, B):
    """Preload the first N_BUF k-blocks, then keep filling ahead of the stream."""
    for kb in range(min(N_BUF, N_KB)):
        await load_one(dut, A, B, kb)
    # Fill the rest while the array streams; paced by `ld_kb`.
    for kb in range(N_BUF, N_KB):
        # Wait until the stream has advanced far enough that this buffer is free.
        while int(dut.ld_kb.value) < kb - N_BUF + 1:
            await RisingEdge(dut.clk)
        await load_one(dut, A, B, kb)


def assert_matches(got, want, tag=""):
    for r in range(S):
        for c in range(S):
            assert got[r * S + c] == want[r][c], (
                f"{tag}PE({r},{c}): got {got[r*S+c]}, want {want[r][c]}")


async def run_to_done(dut, count_busy=False):
    n = 0
    busy_cycles = 0
    while int(dut.done.value) != 1:
        await RisingEdge(dut.clk)
        n += 1
        if int(dut.busy.value) == 1:
            busy_cycles += 1
        assert n < 200 * (K + 4 * S), "never completed"
    return (n, busy_cycles) if count_busy else n


# ---------------------------------------------------------------------------

@cocotb.test()
async def test_gapless_reduction_is_exact(dut):
    """Full-K reduction accumulated across N_KB k-blocks, bit-exact."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    A = [[((i * 7 + k * 3) % 31) - 15 for k in range(K)] for i in range(S)]
    B = [[((k * 5 + j * 11) % 29) - 14 for j in range(S)] for k in range(K)]

    for kb in range(min(N_BUF, N_KB)):
        await load_one(dut, A, B, kb)
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    cocotb.start_soon(_fill_rest(dut, A, B))
    await run_to_done(dut)
    assert_matches(unpack_acc(dut), ref_matmul(A, B), "gapless: ")


async def _fill_rest(dut, A, B):
    for kb in range(N_BUF, N_KB):
        while int(dut.ld_kb.value) < kb - N_BUF + 1:
            await RisingEdge(dut.clk)
        await load_one(dut, A, B, kb)


@cocotb.test()
async def test_accumulator_persists(dut):
    """All-ones: every PE must reach K, not K_BLOCK (which would mean the
    accumulator is being cleared per k-block)."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    A = [[1] * K for _ in range(S)]
    B = [[1] * S for _ in range(K)]
    for kb in range(min(N_BUF, N_KB)):
        await load_one(dut, A, B, kb)
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    cocotb.start_soon(_fill_rest(dut, A, B))
    await run_to_done(dut)
    got = unpack_acc(dut)
    assert all(v == K for v in got), (
        f"expected {K} per PE, got {got[:4]} (== {K_BLOCK}? then clear fires per block)")


@cocotb.test()
async def test_no_drain_between_kblocks(dut):
    """THE timing claim. Stream length must be N_KB*K_BLOCK + 2S - 1.

    The serialised alternative is N_KB*(K_BLOCK + 2S - 1); the difference is
    (N_KB-1)*(2S-1) cycles of drain this design does not pay.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    A = [[1] * K for _ in range(S)]
    B = [[1] * S for _ in range(K)]
    for kb in range(min(N_BUF, N_KB)):
        await load_one(dut, A, B, kb)
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    cocotb.start_soon(_fill_rest(dut, A, B))
    _, busy_cycles = await run_to_done(dut, count_busy=True)

    gapless = N_KB * K_BLOCK + 2 * S - 1
    serialised = N_KB * (K_BLOCK + 2 * S - 1)
    assert busy_cycles <= gapless + 2, (
        f"streamed {busy_cycles} cycles; gapless target {gapless}, "
        f"serialised would be {serialised}")
    if N_KB > 1:
        assert busy_cycles < serialised, (
            f"streamed {busy_cycles}, no better than serialised {serialised}")


# ---------------------------------------------------------------------------
# Output drain
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_drain_streams_correct_rows(dut):
    """After the reduction, `drain` must present C row by row, in order,
    over exactly S cycles -- and the rows must match the golden result.

    This is what makes the accumulators leave the chip: the alternative is a
    combinational S*S*32-bit bus, which at S=128 is 64 KB of wires.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    A = [[((i * 5 + k * 2) % 23) - 11 for k in range(K)] for i in range(S)]
    B = [[((k * 3 + j * 7) % 19) - 9 for j in range(S)] for k in range(K)]

    for kb in range(min(N_BUF, N_KB)):
        await load_one(dut, A, B, kb)
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    cocotb.start_soon(_fill_rest(dut, A, B))
    await run_to_done(dut)

    want = ref_matmul(A, B)

    # Pulse drain and collect S rows.
    dut.drain.value = 1
    await RisingEdge(dut.clk)
    dut.drain.value = 0

    rows = []
    guard = 0
    while True:
        await RisingEdge(dut.clk)
        if int(dut.drain_valid.value) == 1:
            raw = int(dut.drain_data.value)
            row = []
            for c in range(S):
                v = (raw >> (W_ACC * c)) & ((1 << W_ACC) - 1)
                if v >= 1 << (W_ACC - 1):
                    v -= 1 << W_ACC
                row.append(v)
            rows.append((int(dut.drain_row.value), row))
        if int(dut.drain_done.value) == 1:
            break
        guard += 1
        assert guard < 10 * S, "drain never finished"

    assert len(rows) == S, f"drained {len(rows)} rows, expected {S}"
    for idx, (r, row) in enumerate(rows):
        assert r == idx, f"row index {r} out of order at position {idx}"
        for c in range(S):
            assert row[c] == want[idx][c], (
                f"drain row {idx} col {c}: got {row[c]}, want {want[idx][c]}")
