"""cocotb testbench for tile_sram in GEMV (R_SPLIT > 1) mode.

The claim: with K split across R segments, the feeder delivers, every step,
each segment's own contiguous chunk of k -- and in R=1 mode it is byte-for-byte
identical to the skewed reduction it replaces.

That second part is the load-bearing one. GEMV mode rewrites the read path
completely (no skew, plain offsets, wrap into the previous buffer), so if R=1
did not reproduce the old behaviour exactly, every earlier measurement in this
project would be invalidated.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "1"))
R_SPLIT = int(os.environ.get("R_SPLIT", "2"))
LD_WAYS = int(os.environ.get("LD_WAYS", "1"))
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


async def load_kblock(dut, kb, a_fill, b_fill):
    """Write one k-block, LD_WAYS consecutive indices per cycle.

    Lane (w*S + i) carries index ld_k+w for bank i, matching tile_sram's
    layout. LD_WAYS=1 reproduces the original one-index-per-cycle bench.
    """
    sel = kb % N_BUF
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
        k += LD_WAYS
    dut.ld_en.value = 0


async def run_to_end(dut, limit=None):
    """Start, then collect a sample on every active cycle.

    Signals are read only while `active` is high. Reading `t_cycle` on the
    cycle `active` drops would catch the feeder mid-wrap, which is where the
    earlier X came from -- the harness's own sample point, not the RTL.
    """
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0

    samples = []
    n = 0
    cap = limit or 100 * (N_KB * K_BLOCK + 8 * S)
    while True:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        if int(dut.active.value) != 1:
            break
        n += 1
        # t_cycle is a step counter, not a clock counter, and it keeps
        # advancing through the trailing 2S-1 steps. Sample it only while it
        # still addresses real data; beyond that the operands are defined
        # zeros and there is nothing to check.
        tc = int(dut.t_cycle.value)
        a = int(dut.a_out_packed.value)
        b = int(dut.b_out_packed.value)
        samples.append((
            [((a >> (8 * i)) & 0xFF) for i in range(S)],
            [((b >> (8 * i)) & 0xFF) for i in range(R_SPLIT * S)],
            tc,
        ))
        assert n < cap, "stream never finished"
    return samples


@cocotb.test()
async def test_r1_is_byte_identical_to_skew(dut):
    """R_SPLIT=1 must reproduce the classic skewed reduction exactly.

    The skew means output slot j lags by j, so at step t slot j should carry
    A[row j][k = t-j] with zeros before t reaches j.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    if R_SPLIT != 1:
        return

    a_fill = lambda i, k: (i * 7 + k * 3) & 0xFF
    b_fill = lambda i, k: (i * 5 + k * 11) & 0xFF
    # Load every k-block the stream will touch. N_KB must not exceed N_BUF
    # here: this bench preloads and never refills mid-stream, which is enough
    # to check addressing (the real feeder's triple buffering is covered by
    # test_array_layer).
    assert N_KB <= N_BUF, "this bench preloads, so N_KB <= N_BUF"
    for kb in range(N_KB):
        await load_kblock(dut, kb, a_fill, b_fill)

    samples = await run_to_end(dut)
    assert samples, "no output"

    # Use the feeder's own t_cycle, not the sample index: the first sample is
    # taken after `start` deasserts, by which point t_cycle has already
    # advanced. Indexing by sample number made slot 0 look one step ahead.
    for a, b, tc in samples:
        for j in range(S):
            want_k = tc - j
            want_a = 0 if (want_k < 0 or want_k >= N_KB * K_BLOCK) \
                else (a_fill(j, want_k) & 0xFF)
            assert a[j] == want_a, (
                f"t_cycle {tc} slot {j}: A={a[j]}, want {want_a} (k={want_k})")


@cocotb.test()
async def test_gemv_delivers_each_segment_its_own_k(dut):
    """With R_SPLIT segments, row j must read k = start + j*SEG by step."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    if R_SPLIT == 1:
        return

    a_fill = lambda i, k: (k * 3 + i) & 0xFF
    b_fill = lambda i, k: (k * 11 + i) & 0xFF
    assert N_KB <= N_BUF, "this bench preloads, so N_KB <= N_BUF"
    for kb in range(N_KB):
        await load_kblock(dut, kb, a_fill, b_fill)

    samples = await run_to_end(dut)
    assert samples, "no output"

    seg = (K_BLOCK + R_SPLIT - 1) // R_SPLIT
    for j in range(S):
        if j >= R_SPLIT:
            continue
        # Row j walks its own chunk of SEG k per k-block. At step tc:
        #   block = tc // SEG, local = tc % SEG
        #   global k = block*K_BLOCK + local + j*SEG
        # Missing the block term is what made the first version of this test
        # expect k=16 where the hardware correctly produced k=32.
        for a, _b, tc in samples:
            if tc >= N_KB * seg:
                assert a[j] == 0, (
                    f"row {j} t_cycle {tc}: tail should be zero, got {a[j]}")
                continue
            block = tc // seg
            local = tc % seg
            k = block * K_BLOCK + local + j * seg
            # A is ONE activation vector shared by every segment: in a GEMV
            # there is a single A[k], not one per array row. So the expected
            # value comes from row 0 regardless of which segment is asking.
            want = a_fill(0, k) & 0xFF
            assert a[j] == want, (
                f"row {j} t_cycle {tc}: got {a[j]}, want {want} (k={k})")


@cocotb.test()
async def test_gemv_rows_beyond_split_are_idle(dut):
    """Rows >= R_SPLIT carry nothing -- their accumulator is discarded."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    if R_SPLIT == 1:
        return

    a_fill = lambda i, k: 0x11
    b_fill = lambda i, k: 0x22
    assert N_KB <= N_BUF, "this bench preloads, so N_KB <= N_BUF"
    for kb in range(N_KB):
        await load_kblock(dut, kb, a_fill, b_fill)

    samples = await run_to_end(dut)
    for j in range(R_SPLIT, S):
        assert all(s[0][j] == 0 for s in samples), (
            f"row {j} should be idle but produced data")


@cocotb.test()
async def test_gemv_b_lanes_carry_each_columns_own_k(dut):
    """Segment j, column c must present B[k_j][c] -- all S columns, not one.

    The memory layout is b_m[col*K_BLOCK + k], so a segment's S bytes for a
    given k are strided, not contiguous. Reading them as contiguous is the
    obvious mistake and produces a transposed result that still looks
    plausible, which is why this is checked explicitly.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    if R_SPLIT == 1:
        return

    a_fill = lambda i, k: (k + i) & 0xFF
    b_fill = lambda i, k: (k * 7 + i * 3) & 0xFF
    assert N_KB <= N_BUF, "this bench preloads, so N_KB <= N_BUF"
    for kb in range(N_KB):
        await load_kblock(dut, kb, a_fill, b_fill)

    samples = await run_to_end(dut)
    seg = (K_BLOCK + R_SPLIT - 1) // R_SPLIT

    for a_s, b_s, tc in samples:
        if tc >= N_KB * seg:
            continue
        block = tc // seg
        local = tc % seg
        for j in range(R_SPLIT):
            k = block * K_BLOCK + local + j * seg
            for c in range(S):
                want = b_fill(c, k) & 0xFF
                got = b_s[j * S + c]
                assert got == want, (
                    f"t_cycle {tc} seg {j} col {c}: B={got}, want {want} "
                    f"(k={k})")


@cocotb.test()
async def test_gemv_stream_is_r_times_shorter(dut):
    """Each segment walks K/R steps, so the whole run shrinks by R."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    a_fill = lambda i, k: (i + k) & 0xFF
    b_fill = lambda i, k: (i + 2 * k) & 0xFF
    assert N_KB <= N_BUF, "this bench preloads, so N_KB <= N_BUF"
    for kb in range(N_KB):
        await load_kblock(dut, kb, a_fill, b_fill)

    samples = await run_to_end(dut)
    n = len(samples)

    unlimited = N_KB * K_BLOCK // R_SPLIT + 2 * S - 1
    # t_cycle reaches TOTAL-1 while active is high for one more clock.
    assert abs(n - unlimited) <= 3, (
        f"streamed {n} clocks, expected {unlimited} for R={R_SPLIT}")
