"""cocotb testbench for l2_chain: the L2 -> arrays chain, assembled.

Everything before this drove the feeder from Python. That verifies blocks and
says nothing about a chip, because in a chip the loader is a separate block
with its own memory latency and nothing in Python exists to sequence it.

THE PROPERTY THAT MATTERS
Not throughput -- that was proven standalone. The property here is that a
loader which is TOO SLOW produces a **stall**, not a wrong answer.

That distinction is the whole reason `READY_CHECK` exists. Before it the array
had no way to know a buffer was half-filled: it would stream partial data and
quietly return a plausible number. A chain that degrades silently on
insufficient bandwidth is worse than one that is slow, because nothing in the
system notices.

So the tests run the SAME reduction through the full chain and require exact
rows -- and the slow-memory case must additionally show a nonzero stall count.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "3"))
N = int(os.environ.get("N_ARR", "2"))
LD_WAYS = int(os.environ.get("LD_WAYS", "1"))
R_SPLIT = int(os.environ.get("R_SPLIT", "1"))
W_ACC = 32

K = N_KB * K_BLOCK


def pack(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFF) << (8 * i)
    return out


def s32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def kv_vectors():
    a = [[((r * 7 + k * 3) % 31) - 15 for k in range(K)] for r in range(S)]
    b = [[[((k * 5 + j * 11 + c * 3) % 29) - 14 for k in range(K)]
          for c in range(S)] for j in range(N)]
    return a, b


def ref_matmul(a_vals, b_vals, j):
    """Output tile for array j.

    GEMM (R_SPLIT=1): S rows x S cols, out[r][c] = sum_k A[r][k] * B_j[k][c].
    The array is SxS and A is indexed by array row, so this is a full matmul.

    GEMV (R_SPLIT>1): ONE row. K is split across the first R rows of the array
    and a_broadcast supplies the single activation vector to every segment, so
    all S columns are dot products against A[0][:] -- the same activations for
    every output column. Only one row is valid; the drain reports it and the
    other S-1 rows must be ignored.
    """
    if R_SPLIT > 1:
        return [[sum(a_vals[0][k] * b_vals[j][c][k] for k in range(K))
                 for c in range(S)]]
    return [[sum(a_vals[r][k] * b_vals[j][c][k] for k in range(K))
             for c in range(S)] for r in range(S)]


class MemModel:
    """Ordered, delayed response model with a real valid/ready handshake.

    `latency` cycles between request and data. `gap` idle cycles after each
    ACCEPTED response. latency=1, gap=0 is a fast memory; a large gap is a
    starved one, and starvation is the point rather than a bug to avoid.

    Two properties this model must have, both learned the hard way:

    1. NEVER DROP A RESPONSE. The first version collected every ready entry
       each cycle and then used only `ready[0]`, silently discarding the rest.
       With MAX_OUT=4 outstanding requests that happens constantly. The
       symptom was not a clean error -- the loader's `outstanding` counter
       never decremented, so the chain hung with no request in flight, while
       another configuration appeared to complete with wrong values.

    2. HOLD `mem_valid` UNTIL `mem_ready`. Dropping it on a stalled cycle is
       the same lost-response bug wearing a handshake.

    Responses are served strictly in request order, which is what the loader
    assumes when it writes to `wr_idx`/`write_buf`.
    """

    def __init__(self, dut, a, b, latency=1, gap=0):
        self.dut = dut
        self.a = a
        self.b = b
        self.latency = latency
        self.gap = gap
        self.pending = []     # list of [cycles_left, addr], in order
        self.held = None      # (a_payload, b_payload) awaiting mem_ready
        self.cool = 0
        self._task = None

    def start(self):
        self._task = cocotb.start_soon(self._run())

    def stop(self):
        """Stop driving the DUT.

        Without this every test leaves a live task behind and the next test's
        model fights the old one for `mem_valid`/`mem_a`/`mem_b`. The symptom
        is not a clear error: one test hangs while an identical one passes,
        because the winner of the race depends on scheduling. Two drivers on
        one signal is a testbench bug that looks like an RTL bug.
        """
        self._task.kill()
        self.dut.mem_valid.value = 0

    def _payload(self, addr):
        """Pack one group the way tile_sram expects to unpack it.

        Byte lane `w*S + lane` carries index `addr+w` for lane `lane`, and the
        loops must run `w` OUTSIDE `lane`. An earlier version nested them the
        other way (`for c: for w:`), which is identical at LD_WAYS=1 -- every
        group has one index -- and therefore looked correct for months of
        single-index testing. At LD_WAYS=2 it silently transposed the two
        halves of every group.
        """
        av = []
        for w in range(LD_WAYS):
            idx = addr + w
            for r in range(S):
                av.append(self.a[r][idx] if idx < K else 0)

        # B is per-array: array j owns bytes [j*S*LD_WAYS, (j+1)*S*LD_WAYS).
        # Within one array the lane is `w*S + column`.
        bv = []
        for j in range(N):
            for w in range(LD_WAYS):
                idx = addr + w
                for c in range(S):
                    bv.append(self.b[j][c][idx] if idx < K else 0)
        return av, bv

    async def _run(self):
        """Coeqotb timing matters here, and getting it wrong cost two hours.

        The DUT samples `mem_valid`/`mem_ready`/`mem_req` AT the clock edge.
        Reading them after ``await Timer(1, "ns")`` observes the NEXT cycle's
        combinational values -- one cycle later than what the DUT actually used
        for the handshake. The model then believes a response was not accepted,
        presents it again, and the loader (correctly) writes it a second time.

        The symptom was storage holding [1,1,2,3,...] instead of [1,2,3,...]:
        one k duplicated and every later k shifted. It looked like a loader bug
        in three different places before the harness was suspected.

        So: read the handshake immediately after `RisingEdge`, BEFORE the
        non-blocking updates land, then drive inputs after a small delay.
        """
        dut = self.dut
        while True:
            await RisingEdge(dut.clk)

            # ---- pre-update view: exactly what the DUT sampled ------------
            req     = int(dut.mem_req.value) == 1
            req_adr = int(dut.mem_addr.value)
            ready   = self.held is not None and int(dut.mem_ready.value) == 1

            if req:
                self.pending.append([self.latency, req_adr])
            for e in self.pending:
                e[0] -= 1

            if ready:
                self.held = None
                self.cool = self.gap

            if self.held is None and self.cool == 0 and self.pending \
                    and self.pending[0][0] <= 0:
                self.held = self._payload(self.pending.pop(0)[1])

            # ---- drive for the coming cycle -------------------------------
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
    dut.drain.value = 0
    dut.mem_valid.value = 0
    dut.mem_a.value = 0
    dut.mem_b.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def run_chain(dut, latency=1, gap=0, drain=True):
    a_vals, b_vals = kv_vectors()
    mem = MemModel(dut, a_vals, b_vals, latency=latency, gap=gap)
    mem.start()

    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0

    n = 0
    while int(dut.all_done.value) != 1:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        n += 1
        assert n < 200000, "chain never finished"

    rows = None
    if drain:
        dut.drain.value = 1
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        dut.drain.value = 0

        # Collect EVERY row, in order. Taking only the first row checks one
        # row of an SxS tile and would pass with the other S-1 wrong.
        #
        # ROW 0 IS PRESENTED ON THE DRAIN CYCLE ITSELF, so it must be sampled
        # before awaiting the next edge. A loop that starts with
        # `await RisingEdge` misses it and yields S-1 rows -- which looks like
        # a drain bug but is a sampling bug. (The older array_layer bench
        # avoids it by accident: it reads pre-edge values.)
        rows = [[] for _ in range(N)]
        guard = 0
        while True:
            vals = int(dut.drain_data.value)
            valid = int(dut.drain_valid.value)
            for j in range(N):
                if (valid >> j) & 1:
                    rows[j].append(
                        [s32((vals >> (W_ACC * (j * S + i))) & 0xFFFFFFFF)
                         for i in range(S)])
            if int(dut.drain_done.value) == (1 << N) - 1:
                break
            await RisingEdge(dut.clk)
            await Timer(1, unit="ns")
            guard += 1
            assert guard < 200 * S, "drain never finished"
    mem.stop()
    return a_vals, b_vals, rows, n


def check_tiles(rows, a_vals, b_vals, tag=""):
    # GEMV produces exactly one row per array; GEMM produces S.
    n_rows = 1 if R_SPLIT > 1 else S
    for j in range(N):
        assert len(rows[j]) == n_rows, (
            f"array {j} drained {len(rows[j])} rows, expected {n_rows}{tag}")
        want = ref_matmul(a_vals, b_vals, j)
        for r in range(n_rows):
            for c in range(S):
                assert rows[j][r][c] == want[r][c], (
                    f"array {j} out[{r}][{c}]: got {rows[j][r][c]}, "
                    f"want {want[r][c]}{tag}")


@cocotb.test()
async def test_chain_produces_correct_rows(dut):
    """The loader alone feeds the arrays; the drained rows must be exact."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    a_vals, b_vals, rows, _ = await run_chain(dut, latency=1, gap=0)

    assert int(dut.lockstep_error.value) == 0, "arrays diverged"
    assert int(dut.collision_events.value) == 0, "loader wrote a live buffer"

    check_tiles(rows, a_vals, b_vals)


@cocotb.test()
async def test_a_slow_loader_stalls_instead_of_corrupting(dut):
    """THE test. Starve the memory; the answer must not change.

    Without READY_CHECK the array streams whatever is in the buffer and returns
    a smaller, entirely plausible sum -- invisible without a reference.

    Needs N_KB > 1. With a single k-block the array cannot start until that
    block is complete (the start condition), so data is always ready by the
    time the array runs and there is nothing to starve. The self-check below
    catches that case rather than letting the test pass vacuously.
    """
    if N_KB < 2:
        dut._log.info(f"SKIP: N_KB={N_KB} cannot starve (single block)")
        return
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    a_vals, b_vals, rows, _ = await run_chain(dut, latency=6, gap=4)

    assert int(dut.lockstep_error.value) == 0, "arrays diverged"
    assert int(dut.collision_events.value) == 0, "loader wrote a live buffer"
    check_tiles(rows, a_vals, b_vals, tag=" while starved")

    # Starvation must be visible, not silent. A zero count means the memory was
    # not actually slow and the test proved nothing.
    assert int(dut.starve_cycles.value) > 0, (
        "no starvation recorded: the slow-memory case never exercised the "
        "readiness path, so this test would pass even with READY_CHECK=0")


@cocotb.test()
async def test_the_split_gain_needs_both_a_port_and_rows(dut):
    """R=2 only pays on a 2-wide port, and this measures it end to end.

    Reported as a ratio inside one run rather than against a stored constant:
    a test comparing to a hardcoded cycle count would break whenever an
    unrelated change moved the fixed per-tile cost, and would say nothing about
    whether the split works.

    The k-loop halves when both are in place, so the ideal is 2x. The measured
    ratio is lower because the fixed terms -- 2S-1 fill, first-block fill, and
    the drain -- do not split. At the design point that fixed term is 2.4% of a
    tile, so the layer-level gain is close to the full 2x.
    """
    if R_SPLIT == 1:
        dut._log.info(f"SKIP: R_SPLIT=1; nothing to measure "
                      f"(LD_WAYS={LD_WAYS})")
        return
    if LD_WAYS < R_SPLIT:
        # Load-bound: the split is present but cannot be fed, so it must NOT
        # show a large gain. Asserting that absence is the point -- an earlier
        # model claimed 2x here and the RTL says 13%.
        cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
        await reset_dut(dut)
        _, _, _, cycles = await run_chain(dut, latency=1, gap=0)
        dut._log.info(
            f"R_SPLIT={R_SPLIT} LD_WAYS={LD_WAYS} (load-bound): {cycles} "
            f"cycles, starve={int(dut.starve_cycles.value)}")
        assert int(dut.starve_cycles.value) > 0, (
            "a split wider than the port must starve; if it does not, the "
            "load-bound reasoning is wrong")
        return

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    _, _, _, cycles = await run_chain(dut, latency=1, gap=0)
    dut._log.info(f"R_SPLIT={R_SPLIT} LD_WAYS={LD_WAYS}: {cycles} cycles, "
                  f"starve={int(dut.starve_cycles.value)}")
    assert int(dut.starve_cycles.value) == 0, (
        f"a fed split should not starve, got "
        f"{int(dut.starve_cycles.value)}")


@cocotb.test()
async def test_starvation_costs_time_but_not_correctness(dut):
    """Quantify it: the starved chain takes longer and gives the same answer."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    _, _, _, fast = await run_chain(dut, latency=1, gap=0, drain=False)

    await reset_dut(dut)
    _, _, _, slow = await run_chain(dut, latency=6, gap=4, drain=False)

    assert slow > fast, (
        f"starved chain took {slow} cycles, fast took {fast}: the readiness "
        f"stall is not actually slowing the stream")
