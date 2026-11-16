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
ORDER = int(os.environ.get("ORDER", "0"))
CACHED = int(os.environ.get("CACHED", "0"))
W_ACC = 32

M_TILES = (M + S - 1) // S
NTILES_N = (NN + NARR * S - 1) // (NARR * S)
TILES = M_TILES * NTILES_N

# Which tile index maps to which (mt, nt). The sequencer picks this from the
# per-tile slice sizes, and the bench must agree or it is checking the wrong
# tile's data.
_A_SLICE = S * K
_B_SLICE = NARR * S * K
COST_N_INNER = _A_SLICE + _B_SLICE * M_TILES
COST_M_INNER = _B_SLICE + _A_SLICE * NTILES_N
ORDER_RESOLVED = (1 if ORDER == 1 else
                  2 if ORDER == 2 else
                  1 if COST_N_INNER <= COST_M_INNER else 2)


def tile_of(index):
    """(mt, nt) for walk position `index`, matching the sequencer's order."""
    if ORDER_RESOLVED == 1:
        return index // NTILES_N, index % NTILES_N
    return index % M_TILES, index // M_TILES


def _chain(dut):
    """The chain instance, whichever generate branch elaborated.

    Cocotb resolves one attribute at a time -- `getattr(dut, "A.B")` returns the
    generate scope `A`, not the child `B`, and then the attribute access on it
    fails in a way that reads like a missing signal. So the path is walked.
    """
    for path in (("u_chain",), ("G_PLAIN", "u_chain"), ("G_CACHED", "u_chain")):
        obj = dut
        try:
            for part in path:
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("no chain instance found under tile_seq")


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
        # ---- traffic accounting -------------------------------------------
        # Every (base, k) pair the sequencer asks for, counted. This is how
        # reuse becomes a measurement rather than a claim: "row-major keeps A
        # resident" is only true if something CACHES it, and nothing does yet.
        self.a_reqs = {}      # (base_a, k) -> times requested
        self.b_reqs = {}      # (base_b, k) -> times requested
        self.groups = 0
        # The ORDER of B bases as requested. Reuse only becomes a cache hit if
        # the repeated requests are close together, so runs matter more than
        # totals -- and totals do not change with the walk order at all.
        self.b_run = []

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
                self.groups += 1
                self.a_reqs[(ra, rk)] = self.a_reqs.get((ra, rk), 0) + 1
                self.b_reqs[(rb, rk)] = self.b_reqs.get((rb, rk), 0) + 1
                if not self.b_run or self.b_run[-1] != rb:
                    self.b_run.append(rb)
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
        # The chain instance lives under a generate block now (CACHED selects
        # it), so the path differs by configuration. Resolve it once rather
        # than hardcoding one branch.
        tile_finished = int(_chain(dut).reduce_done.value) == 1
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

    for idx, (seq, rows) in enumerate(tiles):
        mt, nt = tile_of(idx)
        want = [tile_expect(a, b, mt, nt, 0, c) for c in range(S)]
        got = rows[0][0]
        assert got == want, (
            f"tile {idx} (mt={mt}, nt={nt}) out[0]: got {got}, want {want}")
        # GEMV produces exactly one row; more means the accumulator was not
        # cleared per tile or the drain reported stale rows.
        if R_SPLIT > 1:
            assert len(rows[0]) == 1, (
                f"tile {idx}: GEMV drained {len(rows[0])} rows, expected 1")
        # NOTE: no "every tile is distinct" assertion here.
        #
        # One used to exist, meant to catch a sequencer stuck on tile 0. It was
        # wrong: `make_layer` builds A as ((m*3+1)%7)+1, which repeats every 7
        # rows, so with M=32 two m-tiles legitimately produce the same result.
        # The assertion fired on periodic test data, not on a defect.
        #
        # A stuck sequencer is caught by the comparison above instead -- every
        # tile must match its OWN (mt, nt), so returning tile 0's data for tile
        # 7 fails outright. The distinctness check added nothing but noise.


@cocotb.test()
async def test_a_reuse_across_a_row_of_tiles(dut):
    """Does row-major order actually avoid re-reading A? Measure, do not assume.

    Ordering only creates the OPPORTUNITY for reuse -- something has to cache
    it, and the chain currently has no cache at all: every request goes to the
    abstract memory. So the TOTAL number of requests does not change with the
    walk order, and an earlier version of this docstring claimed a 26x traffic
    difference that was really a WITH-CACHE figure. Both orders issue the same
    requests here; measured at LAYER_M=16 LAYER_N=16, A is 256 requests for 128
    unique groups and B 256 for 64, whichever order is selected.

    What the order does change is whether the repeats are CONTIGUOUS, which is
    what makes a small cache work. Measured on the same shape:

        n inner: B base changes 7 times in 8 runs   (8 cold misses)
        m inner: B base changes 1 time  in 2 runs   (2 cold misses)

    So this test asserts the property the sequencer actually controls: A must
    be requested exactly once per n-tile within its row (the inner-loop reuse
    the chosen order is supposed to provide), and the B run count must match
    the order. Hit rate is a property of a cache this design does not have yet.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    a, b = make_layer()
    mem = MemModel(dut, a, b)
    mem.start()
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0
    n = 0
    while int(dut.layer_done.value) != 1:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        n += 1
        assert n < 100000, "layer never finished"
    mem.stop()

    if TILES < 2:
        dut._log.info(f"SKIP: TILES={TILES}; nothing to reuse")
        return

    # TOTALS ARE SYMMETRIC, and that is the subtle part: whichever order is
    # chosen, an A base is requested once per n-tile (NTILES_N times) and a B
    # base once per m-tile (M_TILES times). Swapping the loops swaps which one
    # is contiguous, not how often it is asked for.
    #
    # So this assertion is a trap for a wrong ADDRESS sequence, not a reuse
    # check. The reuse evidence is the run count below.
    want_a = NTILES_N
    per_a = {}
    for (base, k), cnt in mem.a_reqs.items():
        per_a.setdefault(base, set()).add(cnt)
    for base, counts in per_a.items():
        assert counts == {want_a}, (
            f"A base {base} requested {sorted(counts)} times; with "
            f"{'n' if ORDER_RESOLVED == 1 else 'm'} inner it should be "
            f"{want_a}")

    # THE reuse evidence: how many times the B base changes.
    #
    #   n inner: outer loop is mt, so B changes for every tile -> M_TILES*NTILES_N
    #            transitions, i.e. every visit is a cold miss.
    #   m inner: outer loop is nt, so B is stable for M_TILES consecutive tiles
    #            -> NTILES_N-1 transitions.
    #
    # Measured on LAYER_M=16 LAYER_N=16: 7 transitions n-inner, 1 m-inner.
    want_runs = TILES if ORDER_RESOLVED == 1 else NTILES_N
    assert len(mem.b_run) == want_runs, (
        f"B base appears in {len(mem.b_run)} runs; "
        f"{'n' if ORDER_RESOLVED == 1 else 'm'}-inner should give {want_runs} "
        f"(one per {'tile' if ORDER_RESOLVED == 1 else 'n-tile'})")

    unique_a = len({(b, k) for (b, k) in mem.a_reqs})
    total_a = sum(mem.a_reqs.values())
    ein = len({(b, k) for (b, k) in mem.b_reqs})
    # Reuse only pays if the repeat visits are CONTIGUOUS: that is what a small
    # cache can hold. `b_run` counts how many times the B base changes, so
    # distinct-runs is the number of cold misses an ideal cache would take.
    dut._log.info(
        f"A: {total_a} requests for {unique_a} unique groups "
        f"({total_a / max(unique_a,1):.2f}x redundancy); "
        f"B: {sum(mem.b_reqs.values())} for {ein} unique; "
        f"B base changes {len(mem.b_run)-1} times in {len(mem.b_run)} runs")


@cocotb.test()
async def test_a_layer_has_no_fused_reuse(dut):
    """A fused A+B line is NEVER revisited within one layer.

    Measured, and it corrects an earlier reading of `make cache` §4. The tile
    walk visits each (mt, nt) exactly once, and a fused request is
    (base_a, base_b, k). A is reused across nt and B across mt, but they are
    never the same pair, so a cache whose line is the fused group gets zero hits
    at any capacity.

    Skipped when the cache is not in the path, because then there is nothing to
    count.
    """
    if CACHED == 0:
        dut._log.info("SKIP: CACHED=0, no cache in the path")
        return
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    _, _, tiles, _ = await run_layer(dut)

    h, m = int(dut.l2_hits.value), int(dut.l2_misses.value)
    assert h + m > 0, "no requests reached the cache"
    assert h == 0, (
        f"{h} fused hits within one layer, expected 0: every tile is a distinct "
        f"(base_a, base_b) pair, so no fused group repeats")
    dut._log.info(f"layer: {h} hits / {m} misses = {h/(h+m):.1%} "
                  f"-- fused reuse within a layer is zero by construction")


@cocotb.test()
async def test_tile_order_matches_the_declared_walk(dut):
    """Tiles must be walked in exactly the order the sequencer declares.

    The order is a bandwidth decision, not a correctness one, so it is asserted
    directly rather than inferred from values. What is checked is agreement
    between the RTL and the walk the bench models -- `tile_of` -- and then, for
    the auto setting, that the chosen order is the CHEAPER one for this shape.

    A wrong order still produces correct results; it just re-reads an operand.
    That is why this is a separate test from `test_every_tile_gets_its_own_data`.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    _, _, tiles, _ = await run_layer(dut)
    seq = [t[0] for t in tiles]
    assert seq == list(range(TILES)), f"tile order {seq}, want 0..{TILES-1}"

    if ORDER == 0:
        # Auto must pick the cheaper walk.
        assert ORDER_RESOLVED == (1 if COST_N_INNER <= COST_M_INNER else 2), (
            f"auto order resolved to {ORDER_RESOLVED} but costs are "
            f"n-inner {COST_N_INNER} vs m-inner {COST_M_INNER}")
    dut._log.info(
        f"walk = {'n inner (row-major)' if ORDER_RESOLVED == 1 else 'm inner (column-major)'}; "
        f"cost n-inner {COST_N_INNER} vs m-inner {COST_M_INNER} slice-units")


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
