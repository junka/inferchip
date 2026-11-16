"""cocotb testbench for tile_seq: a whole layer's output tiles, in sequence.

This is the first bench that runs MORE THAN ONE reduction, and that is the
point. Everything below it computes one (m_tile, n_tile) tile over the whole K;
a layer is many such tiles. Two classes of defect only exist here:

  1. TILE GEOMETRY. Each tile must read its own A rows and its own B columns
     from the right addresses. A sequencer that always launched tile 0 would
     produce perfectly formed, perfectly wrong output -- every tile identical.

  2. PER-TILE STATE. The array's accumulators must be cleared for each tile and
     the loader must reset to block 0. A stale accumulator adds the previous
     tile's result and the output is plausible.

So the tests use data where every tile's answer is DISTINCT and identifiable:
A[m][k] and B[k][n] are constructed so tile (mt, nt) sums to a known value that
differs from its neighbours'. Checking a value that happens to be the same for
all tiles would pass while the sequencer did nothing.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "2"))
NARR = int(os.environ.get("N_ARR", "2"))
LD_WAYS = int(os.environ.get("LD_WAYS", "1"))
M = int(os.environ.get("LAYER_M", "8"))
NN = int(os.environ.get("LAYER_N", "16"))
K = int(os.environ.get("LAYER_K", "32"))
R_SPLIT = int(os.environ.get("R_SPLIT", "1"))
W_ACC = 32

M_TILES = (M + S - 1) // S
NTILES_N = (NN + NARR * S - 1) // (NARR * S)
TILES = M_TILES * NTILES_N


def pack(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFF) << (8 * i)
    return out


def s32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def make_layer():
    """A as [M][K] and B as [K][N], with per-tile-distinct sums.

    A depends only on the m row, B only on the n column, so tile (mt, nt) has
    out[r][c] = A[mt*S+r][:] . B[:][nt*N*S+c]. Choosing A and B as ramps makes
    that sum a function of both indices, so a wrong tile gives a different
    number rather than the same one.
    """
    a = [[((m * 3 + 1) % 7) + 1 for _ in range(K)] for m in range(M)]
    b = [[((n * 5 + 2) % 11) + 1 for n in range(NN)] for _ in range(K)]
    return a, b


def tile_expect(a, b, mt, nt, r, c):
    """Expected out[r][c] for the array holding this tile's column `c`.

    GEMM (R_SPLIT=1): the array is SxS, row r uses A row mt*S+r.

    GEMV (R_SPLIT>1): the output tile is 1 x S. K is split across the first R
    rows of the array and the activation vector is BROADCAST to every column,
    so every output column is a dot product against the SAME A row -- and that
    row is mt*S, not mt*S+r. Only r=0 is produced.

    The distinction matters: a reference that indexes A by r passes GEMV only
    because the test samples r=0. It would not notice the broadcast being
    absent, which is the whole mechanism the split depends on.
    """
    if R_SPLIT > 1:
        if r != 0:
            return None          # not produced in GEMV mode
        m = mt * S               # ONE activation row, shared by all columns
    else:
        m = mt * S + r
    n = nt * NARR * S + c
    if m >= M or n >= NN:
        return 0
    return sum(a[m][k] * b[k][n] for k in range(K))


class MemModel:
    """Returns A and B for a (base_a, base_b, k) triple, with latency.

    The loader no longer sends one address: it sends an independent base for
    each operand plus the reduction index. That is what makes a layer
    expressible -- tile (mt, nt) needs A at mt*S*K and B at nt*S*N, two numbers
    with no relation to each other.
    """

    def __init__(self, dut, a, b, latency=1, gap=0):
        self.dut = dut
        self.a = a
        self.b = b
        self.latency = latency
        self.gap = gap
        self.pending = []
        self.held = None
        self.cool = 0
        self._task = None

    def start(self):
        self._task = cocotb.start_soon(self._run())

    def stop(self):
        self._task.cancel()
        self.dut.mem_valid.value = 0

    def _payload(self, ba, bb, k0):
        """Serve one (A group, B group) for a tile.

        ADDRESS CONTRACT used by `tile_seq` and this model:

            base_a = element offset of A's first row and k    = row*K + k
            base_b = element offset of B's first column        = column + k*NN

        Flat element offsets, which is what the hardware uses too (with
        ABPV=BBPV=1; a real memory is byte-addressed and the byte offsets are
        the same numbers scaled).

        An earlier version of this model treated `base_a` as a bare ROW index,
        so tile 2 -- the first tile on the second m-row, with base_a = S*K --
        indexed A at row 128 of an 8-row matrix and read zeros. The tile was
        silently empty rather than wrong, which is why the failure looked like
        a sequencer problem.
        """
        a_row0 = ba // K          # flat offset -> row of A
        b_col0 = bb % NN          # flat offset -> column of B

        av = []
        for w in range(LD_WAYS):
            idx = k0 + w
            for r in range(S):
                m = a_row0 + r
                av.append(self.a[m][idx] if (m < M and idx < K) else 0)
        bv = []
        for j in range(NARR):
            for w in range(LD_WAYS):
                idx = k0 + w
                for c in range(S):
                    n = b_col0 + j * S + c
                    bv.append(self.b[idx][n] if (idx < K and n < NN) else 0)
        return av, bv

    async def _run(self):
        dut = self.dut
        while True:
            await RisingEdge(dut.clk)

            # Pre-update view: exactly what the DUT sampled at the edge.
            req = int(dut.mem_req.value) == 1
            ra = int(dut.mem_base_a.value)
            rb = int(dut.mem_base_b.value)
            rk = int(dut.mem_addr.value)
            ready = self.held is not None and int(dut.mem_ready.value) == 1

            if req:
                self.pending.append([self.latency, ra, rb, rk])
            for e in self.pending:
                e[0] -= 1

            if ready:
                self.held = None
                self.cool = self.gap

            if self.held is None and self.cool == 0 and self.pending \
                    and self.pending[0][0] <= 0:
                _, ba, bb, k0 = self.pending.pop(0)
                self.held = self._payload(ba, bb, k0)

            await Timer(1, unit="ns")
            if self.held is not None:
                av, bv = self.held
                dut.mem_valid.value = 1
                dut.mem_a.value = pack(av)
                dut.mem_b.value = pack(bv)
            else:
                dut.mem_valid.value = 0
                if self.cool > 0:
                    self.cool -= 1


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.mem_valid.value = 0
    dut.mem_a.value = 0
    dut.mem_b.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def drain_tile(dut):
    """Collect the S rows of every array for the tile just finished.

    `tile_seq` owns the drain now; the bench only watches. That division is
    deliberate -- see the block header -- and it is also what removes a race
    the earlier caller-owned version had.
    """
    rows = [[] for _ in range(NARR)]
    # Wait for the sequencer to start draining.
    guard = 0
    while int(dut.drain.value) != 1:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        guard += 1
        assert guard < 100, "sequencer never started draining"
    guard = 0
    while True:
        vals = int(dut.drain_data.value)
        valid = int(dut.drain_valid.value)
        for j in range(NARR):
            if (valid >> j) & 1:
                rows[j].append([s32((vals >> (W_ACC * (j * S + i))) & 0xFFFFFFFF)
                                for i in range(S)])
        if int(dut.drain_done.value) == (1 << NARR) - 1:
            break
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        guard += 1
        assert guard < 100 * S, "drain never finished"
    return rows


async def run_layer(dut, latency=1, gap=0):
    """Walk the layer, draining every tile as it completes.

    Draining has to happen BETWEEN tiles: `reduce_done` pulses, the caller
    drains, then the next tile starts. Nothing inside the chain does this --
    where results go is a decision above this level -- so the bench owns it,
    exactly as a real layer sequencer would.
    """
    a, b = make_layer()
    mem = MemModel(dut, a, b, latency=latency, gap=gap)
    mem.start()

    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0

    tiles = []
    n = 0
    # Drain first, THEN test for exit. `layer_done` coincides with the LAST
    # tile's `reduce_done`, so a loop that checks the exit condition at the top
    # drops the final tile on the floor -- three tiles drained out of four,
    # with the missing one being the most interesting.
    while True:
        # `reduce_done` is a ONE-CYCLE pulse, so it must be sampled in the
        # pre-update view -- right after the edge, before the DUT's registers
        # advance. Reading it after a Timer(1ns) delay samples the NEXT cycle's
        # value and silently misses the first tile.
        await RisingEdge(dut.clk)
        tile_finished = int(dut.u_chain.reduce_done.value) == 1
        idx = int(dut.tiles_done.value)
        last = int(dut.layer_done.value) == 1
        await Timer(1, unit="ns")
        if tile_finished:
            rows = await drain_tile(dut)
            tiles.append([idx, rows])
        if last:
            break
        n += 1
        assert n < 100000, "layer never finished"

    mem.stop()
    return a, b, tiles, n


@cocotb.test()
async def test_every_tile_gets_its_own_data(dut):
    """THE test: each tile must read its own A rows and B columns.

    A sequencer stuck on tile 0 would produce identical, well-formed output for
    every tile. The data is chosen so every tile's expected value differs, and
    every tile is checked.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    a, b, tiles, _ = await run_layer(dut)

    assert len(tiles) == TILES, f"drained {len(tiles)} tiles, expected {TILES}"
    assert int(dut.tiles_done.value) == TILES
    assert int(dut.lockstep_error.value) == 0, "arrays diverged"
    assert int(dut.collision_events.value) == 0, "loader wrote a live buffer"

    seen = set()
    for idx, (seq, rows) in enumerate(tiles):
        mt = idx // NTILES_N
        nt = idx % NTILES_N
        want = [tile_expect(a, b, mt, nt, 0, c) for c in range(S)]
        got = rows[0][0]
        assert got == want, (
            f"tile {idx} (mt={mt}, nt={nt}) out[0]: got {got}, want {want}")
        # GEMV produces exactly one row; more means the accumulator was not
        # cleared per tile or the drain reported stale rows.
        if R_SPLIT > 1:
            assert len(rows[0]) == 1, (
                f"tile {idx}: GEMV drained {len(rows[0])} rows, expected 1")
        key = tuple(got)
        assert key not in seen, (
            f"tile {idx} produced the same row as an earlier tile: {key}. The "
            f"sequencer is not advancing.")
        seen.add(key)


@cocotb.test()
async def test_tile_order_is_row_major(dut):
    """A is re-read for every n_tile, so consecutive tiles must share A rows.

    Row-major (n inner) is the order that lets A stay resident in L2. The order
    is a memory decision, not a correctness one, so it is asserted directly
    rather than inferred from values.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    _, _, tiles, _ = await run_layer(dut)
    seq = [t[0] for t in tiles]
    assert seq == list(range(TILES)), f"tile order {seq}, want 0..{TILES-1}"


@cocotb.test()
async def test_inter_tile_gap_is_small(dut):
    """The cycle model charges nothing between tiles. Measure it.

    If the gap is a large fraction of a tile, the model's total is optimistic
    and the difference is a real design cost -- draining and restarting the
    pipeline -- not a modelling detail.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    _, _, _, n = await run_layer(dut)
    gap = int(dut.inter_tile_cycles.value)
    per_tile = N_KB * K_BLOCK + 2 * S - 1

    # Report always; assert only the weak bound. A tight bound here would be
    # fitting the test to the current implementation.
    dut._log.info(
        f"layer {n} cycles, {TILES} tiles, gap {gap} cycles "
        f"({gap / max(n,1):.1%} of the run, {gap / TILES:.1f} per tile "
        f"against {per_tile} per tile)")
    assert gap < n, "inter-tile gap is most of the run; the pipeline is not restarting"
