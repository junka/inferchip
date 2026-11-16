"""cocotb testbench for l2_chain_cached: the chain against a real memory level.

`l2_chain` has always been verified against an abstract delayed model. This
bench is the first time a reduction in the chain reads operands that came
through a level which either HAD them or did not -- and it is the first
opportunity to check `make cache` §4's prediction against the stream the
hardware actually emits, rather than a bench-authored pattern.

Three things, in order of how badly they would hurt:

  1. CORRECTNESS. The drained rows must be bit-exact. A cache in the operand
     path is a new way to be silently wrong, and the existing chain tests would
     not catch it because they bypass the cache.
  2. NO LOST REQUESTS. The glue must not drop the loader's pulses. `groups_loaded`
     must equal N_KB*K_BLOCK/LD_WAYS exactly; short means fetches vanished,
     which corrupts rather than slows.
  3. THE HIT RATE. Report it, and print the model's estimate beside it. Do not
     assert equality -- the model's capacity is in k-groups and this bench's
     `LINES` is a sample of that, so the two are not the same quantity. What is
     asserted is the RELATIONSHIP the model claims: a working set that fits
     gives repeated-tile hits, one that does not gives none.

The backing store is slow and holds its data, because a memory model that
presents and drops is the failure this chain has already had to fix twice.
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
K_BLOCK = int(os.environ.get("K_BLOCK", "16"))
N_KB = int(os.environ.get("N_KB", "2"))
N = int(os.environ.get("N_ARR", "2"))
LD_WAYS = int(os.environ.get("LD_WAYS", "1"))
LINES = int(os.environ.get("CACHE_LINES", "8"))
W_ACC = 32

K = N_KB * K_BLOCK
GROUPS = K // LD_WAYS


def pack(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFF) << (8 * i)
    return out


def s32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def kv_vectors():
    # NB: the comprehension variable must not be `k` -- it shadows the module
    # level K-derived names and Python then reports UnboundLocalError in a way
    # that reads like a missing variable rather than a shadowing bug.
    a = [[((r * 7 + kk * 3) % 31) - 15 for kk in range(K)] for r in range(S)]
    b = [[[((kk * 5 + j * 11 + c * 3) % 29) - 14 for kk in range(K)]
          for c in range(S)] for j in range(N)]
    return a, b


class Backing:
    """Delayed memory that holds its response until taken."""

    def __init__(self, dut, a, b, latency=1):
        self.dut = dut
        self.a = a
        self.b = b
        self.latency = latency
        self.pending = []
        self.held = None
        self._task = None

    def start(self):
        self._task = cocotb.start_soon(self._run())

    def stop(self):
        self._task.cancel()
        self.dut.mem_valid.value = 0

    def _payload(self, ba, bb, k0):
        av = []
        for w in range(LD_WAYS):
            idx = k0 + w
            for r in range(S):
                av.append(self.a[r][idx] if idx < K else 0)
        bv = []
        for j in range(N):
            for w in range(LD_WAYS):
                idx = k0 + w
                for c in range(S):
                    bv.append(self.b[j][c][idx] if idx < K else 0)
        return av, bv

    async def _run(self):
        dut = self.dut
        while True:
            await RisingEdge(dut.clk)
            # Pre-update view: exactly what the DUT sampled at the edge.
            req = int(dut.mem_req.value) == 1
            rk = int(dut.mem_addr.value)
            ra = int(dut.mem_base_a.value)
            rb = int(dut.mem_base_b.value)
            ready = self.held is not None and int(dut.mem_ready.value) == 1

            if req:
                self.pending.append([self.latency, ra, rb, rk])
            for e in self.pending:
                e[0] -= 1
            if ready:
                self.held = None

            if self.held is None and self.pending and self.pending[0][0] <= 0:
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


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.base_a.value = 0
    dut.base_b.value = 0
    dut.drain.value = 0
    dut.mem_valid.value = 0
    dut.mem_a.value = 0
    dut.mem_b.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def run_once(dut, saw_done=None):
    """One reduction, sampled so the one-cycle `all_done` pulse is not missed.

    `all_done` is `&done`, and `done` is a single-cycle pulse out of each
    array. Reading it after a Timer(1ns) delay samples the NEXT cycle and
    misses it -- which looks like "the chain never finished" while `idle` is
    already high. Returns the cycle count.
    """
    dut.start.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.start.value = 0

    n = 0
    seen = False
    while n < 200000:
        await RisingEdge(dut.clk)
        if int(dut.all_done.value) == 1:
            seen = True
        await Timer(1, unit="ns")
        n += 1
        if seen and int(dut.idle.value) == 1:
            break
    assert seen, "chain never finished"
    if saw_done is not None:
        saw_done.append(seen)
    return n


async def run_chain(dut, latency=1):
    a, b = kv_vectors()
    back = Backing(dut, a, b, latency=latency)
    back.start()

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

    dut.drain.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.drain.value = 0

    rows = [[] for _ in range(N)]
    guard = 0
    while True:
        vals = int(dut.drain_data.value)
        valid = int(dut.drain_valid.value)
        for j in range(N):
            if (valid >> j) & 1:
                rows[j].append([s32((vals >> (W_ACC * (j * S + i))) & 0xFFFFFFFF)
                                for i in range(S)])
        if int(dut.drain_done.value) == (1 << N) - 1:
            break
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        guard += 1
        assert guard < 100 * S, "drain never finished"

    back.stop()
    return a, b, rows, n


@cocotb.test()
async def test_cached_chain_is_bit_exact(dut):
    """A cache in the operand path is a new way to be silently wrong."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    a, b, rows, _ = await run_chain(dut)

    assert int(dut.lockstep_error.value) == 0, "arrays diverged"
    assert int(dut.collision_events.value) == 0, "loader wrote a live buffer"
    for j in range(N):
        assert len(rows[j]) == S, f"array {j} drained {len(rows[j])} rows"
        for r in range(S):
            for c in range(S):
                want = sum(a[r][k] * b[j][c][k] for k in range(K))
                assert rows[j][r][c] == want, (
                    f"array {j} out[{r}][{c}]: got {rows[j][r][c]}, want {want}")
    dut._log.info(f"l2: {int(dut.l2_hits.value)} hits, "
                  f"{int(dut.l2_misses.value)} misses, "
                  f"{int(dut.l2_stall_cycles.value)} stall cycles")


@cocotb.test()
async def test_no_request_is_lost(dut):
    """groups_loaded must be exactly GROUPS: short means fetches vanished.

    The loader presents `mem_req` as a one-cycle pulse and does not check
    whether the cache took it. Without the hold in this wrapper, requests
    presented while the cache was busy are discarded -- measured on a bare
    cache as 4 issued, 1 served. A lost fetch returns the wrong k.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    _, _, _, _ = await run_chain(dut)

    got = int(dut.groups_loaded.value)
    assert got == GROUPS, (
        f"{got} groups loaded, expected {GROUPS} "
        f"({GROUPS - got} requests lost between loader and cache)")


@cocotb.test()
async def test_rerunning_a_tile_hits_and_is_faster(dut):
    """THE measurement this block exists for.

    Run the same reduction twice. The second pass asks for exactly the groups
    the first installed, so with enough lines it must hit every time -- and
    because a hit needs no memory round trip, it must also be FASTER.

    That is the reuse `make cache` §4 predicts, measured on the stream the
    hardware actually emits rather than on a bench-authored pattern. A hit rate
    that does not translate into cycles saved would mean the cache sits off the
    critical path, which is the failure mode a hit-count alone cannot see.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    a, b = kv_vectors()
    back = Backing(dut, a, b, latency=1)
    back.start()

    cold = await run_once(dut)
    h1, m1 = int(dut.l2_hits.value), int(dut.l2_misses.value)
    warm = await run_once(dut)
    h2, m2 = int(dut.l2_hits.value), int(dut.l2_misses.value)
    back.stop()

    second_hits = h2 - h1
    second_misses = m2 - m1
    dut._log.info(
        f"LINES={LINES}: cold pass {cold} cycles ({h1} hits/{m1} misses); "
        f"warm pass {warm} cycles ({second_hits} hits/{second_misses} misses)")

    if LINES < GROUPS:
        # Working set does not fit: the model's "0% below capacity" claim.
        assert second_hits == 0, (
            f"LINES={LINES} < {GROUPS} groups, but the warm pass hit "
            f"{second_hits} times; capacity is not covering the working set")
    else:
        assert second_misses == 0, (
            f"LINES={LINES} >= {GROUPS} groups, so the warm pass should miss "
            f"nothing, got {second_misses}")
        assert second_hits == GROUPS, (
            f"warm pass: {second_hits} hits, expected {GROUPS}")
        assert warm < cold, (
            f"warm pass took {warm} cycles, cold {cold}: the hits did not "
            f"translate into time, so the cache is not on the critical path")


@cocotb.test()
async def test_the_cache_actually_serves_something(dut):
    """Report the hit rate, and require it to be a real number, not a claim.

    Two runs of this layer's single reduction ask for the same groups only if
    the reduction repeats them -- it does not within one tile, so the expected
    rate here is close to zero and that is the correct answer for one
    reduction. The point of the test is that hits and misses ACCOUNT for every
    group, so the rate is meaningful rather than partial.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)

    _, _, _, _ = await run_chain(dut)

    h, m = int(dut.l2_hits.value), int(dut.l2_misses.value)
    assert h + m == GROUPS, (
        f"{h} hits + {m} misses = {h + m}, expected {GROUPS}: the counters "
        f"must account for every request or the rate is meaningless")
    dut._log.info(f"LINES={LINES}: {h}/{GROUPS} hits = {h/GROUPS:.1%} "
                  f"(one reduction repeats no group)")
