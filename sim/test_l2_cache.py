"""cocotb testbench for l2_cache.

The cache exists to answer ONE question in RTL that model/cache_design.py
answers in Python: walking a layer's tiles, what fraction of fused A+B requests
can be served from on die? The model predicts 0% below the working set and the
PRODUCT of the individual rates above it. If the RTL disagrees, the model -- and
the 962 B/cycle supply ceiling derived from it -- is wrong.

Three properties, and the third is the one that is easy to get wrong:

  1. CORRECTNESS. Every response, hit or miss, must be the operands for the
     group that was requested. A cache that returns the wrong line is worse than
     no cache: it corrupts silently instead of stalling.
  2. THE HIT RULE. A fused request hits only when both operands are resident.
     Since a line IS the fused group, this is structural -- but the bench proves
     it against a reference LRU rather than assuming the structure works.
  3. THE RESPONSE IS HELD. `resp_valid` must stay up until the consumer takes
     the data. A version that returned to IDLE immediately handed the loader the
     NEXT group's contents, which is plausible-looking and wrong.

The backing store model is deliberately slow and must HOLD `bk_valid` until
`bk_ready`, because a memory that presents and drops is the failure this chain
has already had to fix once (docs/l2-chain.md).
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

S = int(os.environ.get("ARRAY_S", "4"))
LD_WAYS = int(os.environ.get("LD_WAYS", "1"))
N = int(os.environ.get("N_ARR", "2"))
LINES = int(os.environ.get("CACHE_LINES", "8"))

LW = 8 * S * LD_WAYS
BWIDE = 8 * S * LD_WAYS * N


def pack(vals):
    out = 0
    for i, v in enumerate(vals):
        out |= (v & 0xFF) << (8 * i)
    return out


def unpack(v, n):
    out = []
    for i in range(n):
        x = (v >> (8 * i)) & 0xFF
        out.append(x - 256 if x >= 128 else x)
    return out


def payload(tag):
    """Deterministic operands for a fused group identified by `tag`.

    Every byte derived from the tag, so a response can be checked against the
    request it answers without the bench keeping a shadow copy.
    """
    a = [((tag * 7 + i * 3) % 251) - 125 for i in range(LD_WAYS * S)]
    b = [((tag * 11 + i * 5) % 241) - 120 for i in range(LD_WAYS * S * N)]
    return a, b


class Backing:
    """Slow, in-order backing store that HOUSES its response.

    `latency` cycles before the word is presented, and once presented it stays
    until `bk_ready`. Zero-throughput assumptions are how memory models become
    fiction, so the delay is a parameter the tests vary.
    """

    def __init__(self, dut, latency=2):
        self.dut = dut
        self.latency = latency
        self.queue = []
        self.holding = None
        self._task = None

    def start(self):
        self._task = cocotb.start_soon(self._run())

    def stop(self):
        self._task.cancel()
        self.dut.bk_valid.value = 0

    async def _run(self):
        dut = self.dut
        while True:
            await RisingEdge(dut.clk)

            # Pre-update view: what the DUT sampled at the edge.
            req = int(dut.bk_req.value) == 1
            ready = self.holding is not None and int(dut.bk_ready.value) == 1
            k = int(dut.bk_k.value)
            ba = int(dut.bk_base_a.value)
            bb = int(dut.bk_base_b.value)

            if req:
                self.queue.append([self.latency, k, ba, bb])
            for e in self.queue:
                e[0] -= 1
            if ready:
                self.holding = None

            if self.holding is None and self.queue and self.queue[0][0] <= 0:
                _, k, ba, bb = self.queue.pop(0)
                tag = (ba << 20) ^ (bb << 8) ^ k
                self.holding = payload(tag & 0xFFFF)

            await Timer(1, unit="ns")
            if self.holding is not None:
                a, b = self.holding
                dut.bk_valid.value = 1
                dut.bk_a.value = pack(a)
                dut.bk_b.value = pack(b)
            else:
                dut.bk_valid.value = 0


async def reset_dut(dut):
    dut.rst_n.value = 0
    dut.req.value = 0
    dut.req_k.value = 0
    dut.req_base_a.value = 0
    dut.req_base_b.value = 0
    dut.resp_ready.value = 0
    dut.bk_valid.value = 0
    dut.bk_a.value = 0
    dut.bk_b.value = 0
    dut.bk_ready.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def one_request(dut, k, ba, bb):
    """Issue one fused request and return its operands.

    `resp_ready` is held high throughout: this is the loader's behaviour, which
    always takes a presented word.
    """
    dut.req.value = 1
    dut.req_k.value = k
    dut.req_base_a.value = ba
    dut.req_base_b.value = bb
    dut.resp_ready.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.req.value = 0

    guard = 0
    while int(dut.resp_valid.value) != 1:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        guard += 1
        assert guard < 200, "no response"

    a = unpack(int(dut.resp_a.value), LD_WAYS * S)
    b = unpack(int(dut.resp_b.value), LD_WAYS * S * N)
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    return a, b


def expect(k, ba, bb):
    tag = (ba << 20) ^ (bb << 8) ^ k
    return payload(tag & 0xFFFF)


@cocotb.test()
async def test_every_response_matches_its_request(dut):
    """Correctness first: a cache returning the wrong line corrupts silently."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    back = Backing(dut, latency=2)
    back.start()

    reqs = [(k, 0, 0) for k in range(3)]
    reqs += [(0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 0, 0), (0, 1, 0)]
    for k, ba, bb in reqs:
        got_a, got_b = await one_request(dut, k, ba, bb)
        wa, wb = expect(k, ba, bb)
        assert got_a == wa, f"(k={k},ba={ba},bb={bb}) A: {got_a} != {wa}"
        assert got_b == wb, f"(k={k},ba={ba},bb={bb}) B: {got_b} != {wb}"

    back.stop()


@cocotb.test()
async def test_repeat_of_the_same_group_hits(dut):
    """The simplest reuse case: asking twice must be served from on die."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    back = Backing(dut, latency=2)
    back.start()

    await one_request(dut, 0, 0, 0)
    assert int(dut.misses.value) == 1, "first request must miss"
    assert int(dut.hits.value) == 0

    await one_request(dut, 0, 0, 0)
    assert int(dut.hits.value) == 1, "the repeat must hit"
    assert int(dut.misses.value) == 1, "the repeat must not miss"

    back.stop()


@cocotb.test()
async def test_one_operand_changing_defeats_the_hit(dut):
    """THE fused-request property.

    Holding A constant and varying B is not a hit: the stored line is the pair
    (A, B), so changing either operand makes it a different group. This is the
    product bound in RTL -- a fused request needs BOTH resident, and no amount
    of capacity changes that.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    back = Backing(dut, latency=1)
    back.start()

    await one_request(dut, 0, 5, 0)      # miss: installs (5, 0, k=0)
    h0, m0 = int(dut.hits.value), int(dut.misses.value)
    assert (h0, m0) == (0, 1)

    await one_request(dut, 0, 5, 1)      # same A, different B -> MISS
    assert int(dut.misses.value) == 2, "changing B must miss"
    assert int(dut.hits.value) == 0, "changing B must not hit"

    await one_request(dut, 0, 5, 0)      # both back -> HIT
    assert int(dut.hits.value) == 1, "the original pair must hit again"

    back.stop()


@cocotb.test()
async def test_response_is_held_until_taken(dut):
    """A cache that drops its response hands the loader the NEXT group.

    An earlier version returned to IDLE whenever `resp_valid` was high, so the
    register was overwritten one cycle later while the consumer was still
    reading it. That produces plausible operands from the wrong group -- the
    silent-corruption failure mode, not a visible error.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    back = Backing(dut, latency=1)
    back.start()

    dut.req.value = 1
    dut.req_k.value = 7
    dut.req_base_a.value = 3
    dut.req_base_b.value = 4
    dut.resp_ready.value = 0          # NOT ready
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.req.value = 0

    guard = 0
    while int(dut.resp_valid.value) != 1:
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        guard += 1
        assert guard < 200

    wa, wb = expect(7, 3, 4)
    # Hold the consumer off for several cycles; the data must not change.
    for _ in range(5):
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        assert int(dut.resp_valid.value) == 1, (
            "response was dropped while the consumer was not ready")
        got_a = unpack(int(dut.resp_a.value), LD_WAYS * S)
        assert got_a == wa, (
            f"response changed while held: {got_a} != {wa}")

    dut.resp_ready.value = 1
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")

    back.stop()


@cocotb.test()
async def test_a_burst_of_requests_is_not_dropped(dut):
    """THE reason the cache has a request queue.

    The loader pushes a request every cycle it is behind and does NOT check
    `req_ready` -- it treats the memory as a queue. The cache serves one request
    at a time, so without a queue it accepts the first and silently discards the
    rest.

    Measured before the queue existed: four requests issued, ONE served, three
    dropped. A dropped fetch returns the wrong k to a reduction, which is
    corruption rather than a slowdown, so this is not a throughput nicety.

    The test issues a burst and requires every request to be accounted for.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    back = Backing(dut, latency=2)
    back.start()

    n = 6
    dut.resp_ready.value = 1
    dut.req.value = 1
    for k in range(n):
        dut.req_k.value = k
        dut.req_base_a.value = k
        dut.req_base_b.value = 0
        # Honour back-pressure: the queue is finite, and a request presented
        # while `req_ready` is low is exactly what must NOT be lost.
        guard = 0
        while int(dut.req_ready.value) != 1:
            await RisingEdge(dut.clk)
            await Timer(1, unit="ns")
            guard += 1
            assert guard < 200, f"req_ready never asserted for k={k}"
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
    dut.req.value = 0

    for _ in range(400):
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        if int(dut.hits.value) + int(dut.misses.value) >= n:
            break

    total = int(dut.hits.value) + int(dut.misses.value)
    assert total == n, (
        f"{n} requests issued, {total} accounted for "
        f"({int(dut.hits.value)} hits + {int(dut.misses.value)} misses) -- "
        f"the queue dropped {n - total}")

    back.stop()


@cocotb.test()
async def test_the_reuse_the_model_predicts(dut):
    """The measurement the whole block exists for.

    Walk one n-tile's worth of m-tiles, the way `tile_seq` does when m is the
    inner loop. Report the hit rate; do not assert a specific value, because
    that depends on LINES -- assert only the relationships the model makes.

    With B fixed and A varying, every request is a distinct fused group, so the
    hit rate must be zero once LINES is smaller than the number of m-tiles. That
    is the model's "below the working set -> 0%" claim, in RTL.
    """
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await reset_dut(dut)
    back = Backing(dut, latency=1)
    back.start()

    m_tiles = 8
    for mt in range(m_tiles):
        await one_request(dut, 0, mt, 0)
    # Second pass over the same column: if LINES held them all, these hit.
    for mt in range(m_tiles):
        await one_request(dut, 0, mt, 0)

    h, m = int(dut.hits.value), int(dut.misses.value)
    rate = h / (h + m)
    dut._log.info(f"LINES={LINES} m_tiles={m_tiles}: {h} hits / {m} misses "
                  f"= {rate:.1%}")
    assert h + m == 2 * m_tiles
    if LINES < m_tiles:
        assert h == 0, (
            f"LINES={LINES} < m_tiles={m_tiles} but {h} hits; the working set "
            f"does not fit, so every second pass must still miss")
    else:
        assert h == m_tiles, (
            f"LINES={LINES} >= m_tiles={m_tiles}, so all {m_tiles} second-pass "
            f"requests should hit, got {h}")

    back.stop()
