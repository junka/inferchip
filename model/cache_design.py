"""The two-level memory design: what each level is *for*, and its limits.

The design has two on-die SRAM levels and neither is a cache. That distinction
is the whole point of this module, because "two-level cache" and "two-level
scratchpad" have completely different failure modes:

  cache       hardware tags, associative lookup, replacement policy. A miss
              stalls by an amount the compiler cannot see. You size it by hit
              rate and you tune it by simulation.
  scratchpad  software decides what is where and when it moves. No tags, no
              lookup, no misses -- a wrong decision is a scheduling bug that
              shows up as a stall, not a cache miss.

Both levels here are scratchpads, and each does a *different* job:

  L1  per-array local SRAM, 192 KB   -> BANDWIDTH. Feed S x S MACs every cycle.
  L2  shared on-die SRAM, 64 MB      -> LATENCY HIDING. Run DRAM ahead.

Conflating them is the easy mistake. Sizing L2 by "what the arrays need"
misses that local SRAM already does that; sizing local SRAM by "what hides
DRAM latency" builds 64 MB of the wrong thing.

Run:  python3 -m model.cache_design
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .cycles import ArrayConfig, TileConfig, model_layer

__all__ = [
    "LatencyBudget",
    "bandwidth_delay_product",
    "per_chunk_timing",
    "latency_budget",
    "level_roles",
    "operand_reuse",
    "FusedReuse",
    "DEFAULT_DRAM_NS",
    "DEFAULT_L2_NS",
]

# Public LPDDR5X figures, loaded. The unloaded figure is ~45-60 ns; under a
# random-access mix with refresh it is 100-150 ns. Using the optimistic number
# is how memory systems get designed into a corner, so the default is the
# loaded one and the sensitivity is reported.
DEFAULT_DRAM_NS = 100.0
# On-die L2 to a local buffer: short wires, no protocol. 10-20 ns is the range
# for a banked on-die crossbar at this scale.
DEFAULT_L2_NS = 15.0


@dataclass
class LatencyBudget:
    name: str
    latency_ns: float
    rate_bytes_per_s: float
    in_flight_bytes: float
    covered_by_bytes: float
    coverage_ratio: float

    @property
    def verdict(self) -> str:
        if self.coverage_ratio >= 10:
            return "ample"
        if self.coverage_ratio >= 3:
            return "adequate"
        return "TIGHT"


def bandwidth_delay_product(rate_bytes_per_s: float,
                            latency_ns: float) -> float:
    """Bytes that must be in flight to keep a link busy.

    This is the number that decides how much buffer a hop needs -- *not* the
    bandwidth and *not* the capacity. At 256 GB/s and 100 ns it is 25 KB, which
    is why "we need 64 MB to cover DRAM latency" is the wrong sentence.
    """
    return rate_bytes_per_s * latency_ns * 1e-9


def per_chunk_timing(m: int = 1560, k: int = 5120, n: int = 15360,
                     n_arrays: int = 20, side: int = 128,
                     k_block: int = 256, clock_ghz: float = 1.5) -> Dict:
    """How long one DRAM chunk and one compute chunk take.

    The ratio of these to DRAM latency is what decides whether double buffering
    is enough. A chunk that takes 2x the DRAM latency is only just covered by
    one refill in flight.
    """
    array = ArrayConfig(side=side, clock_ghz=clock_ghz)
    tile = TileConfig(k_block=k_block)

    # One buffer exposes the full DRAM time; two-overlap gives the floor.
    one = model_layer("t", m, k, n, ArrayConfig(side=side, clock_ghz=clock_ghz,
                                               buffer_stages=1),
                      tile, n_arrays).cycles
    many = model_layer("t", m, k, n, array, tile, n_arrays).cycles

    dram_cycles = one.total_cycles - one.compute_cycles
    chunks = many.m_tiles * many.n_tiles_per_array * many.k_blocks
    ns_per_cycle = 1e9 / (clock_ghz * 1e9)

    # ---- the window a refill actually has to land in ---------------------
    # `dram_cycles/chunks` is the layer's DRAM time averaged over every chunk.
    # That is a THROUGHPUT figure and it is fine as one, but it is not the
    # window a prefetch must arrive inside -- and using it as though it were
    # produced a nonsense answer: 6 ns per chunk, so "N_BUF=3 covers 12 ns",
    # so any realistic latency needed 11-85 buffers.
    #
    # The window is the time the ARRAY spends consuming one k-block, because
    # that is how long a buffer is in use before it is needed again:
    #
    #     steady-state period per k-block = k_block cycles   (gapless)
    #     N_BUF=3 gives two k-blocks of prefetch depth
    #
    # At S=128, k_block=256, 1.5 GHz that is 171 ns per k-block and 341 ns of
    # slack -- which covers every latency this project has considered.
    kblock_ns = k_block * ns_per_cycle
    return {
        "chunks": chunks,
        "dram_cycles": dram_cycles,
        "compute_cycles": many.compute_cycles,
        "dram_ns_per_chunk": dram_cycles / chunks * ns_per_cycle,
        "compute_ns_per_chunk": many.compute_cycles / chunks * ns_per_cycle,
        "kblock_ns": kblock_ns,
        "prefetch_ns_2buf": 2 * kblock_ns,
        "total_cycles": many.total_cycles,
        "dram_bound": dram_cycles > many.compute_cycles,
    }


def latency_budget(dram_ns: float = DEFAULT_DRAM_NS,
                   l2_ns: float = DEFAULT_L2_NS,
                   # The HBM4E design point. These were 256 GB/s and 0.20 TB/s
                   # -- the LPDDR5X figures -- long after the decision moved,
                   # the same stale-default failure as ArrayConfig.chip_dram_gbs
                   # in model/cycles.py. Every ratio this function produces is
                   # `buffer / bandwidth_delay_product`, so they were all
                   # inflated by the same factor: DRAM->L2 by 32x, and
                   # L2->local by 14x.
                   dram_gbs: float = 8200.0,
                   l2_tb_s: float = 2.88,
                   n_buf: int = 3,
                   local_kb: float = 192.0,
                   l2_mb: float = 64.0) -> List[LatencyBudget]:
    """Bytes-in-flight requirement for each hop, against the buffer that covers it."""
    rows = []
    for name, lat, rate, covered in [
        ("DRAM -> L2", dram_ns, dram_gbs * 1e9,
         l2_mb * 1024 * 1024),
        ("L2 -> local", l2_ns, l2_tb_s * 1e12,
         local_kb * 1024 * n_buf),
    ]:
        bdp = bandwidth_delay_product(rate, lat)
        rows.append(LatencyBudget(
            name=name, latency_ns=lat, rate_bytes_per_s=rate,
            in_flight_bytes=bdp, covered_by_bytes=covered,
            coverage_ratio=covered / bdp if bdp else 0.0))
    return rows


def level_roles() -> List[Dict[str, object]]:
    """One row per level: what it is, what it is for, what would break it."""
    return [
        {
            "level": "L1 local SRAM",
            "capacity": "192 KB per array (5.25 MB total)",
            "role": "BANDWIDTH -- one operand byte pair per MAC column per cycle",
            "kind": "scratchpad",
            "hard_number": "512 B/cycle per array, 10-16 TB/s chip-wide",
            "fails_when": "the port is narrower than the array's demand, or the "
                          "macro shape (768 x 2 Kbit banks) cannot be built",
            "hardware": "rtl/tile_sram.sv + rtl/sram_port.sv (verified)",
        },
        {
            "level": "L2 shared SRAM",
            "capacity": "64 MB (18 mm2, 5.5% of die)",
            "role": "LATENCY HIDING -- keep DRAM running ahead of the arrays",
            "kind": "scratchpad",
            "hard_number": "0.17-0.20 TB/s of read demand (model/cycles.py)",
            "fails_when": "the scheduler cannot predict what to prefetch; "
                          "capacity is not the issue, ordering is -- and the "
                          "fused A+B request shape caps reuse at the product "
                          "of the individual hit rates (section 4)",
            "hardware": "NOT BUILT -- model/l2.py only; mem_* in RTL is an "
                        "abstract delayed model",
        },
    ]


@dataclass
class FusedReuse:
    """What a scratchpad can achieve given the loader's REQUEST SHAPE.

    The chain issues requests as fused pairs: one cycle asks for A at
    (base_a, k) and B at (base_b, k) together, and one response carries both.
    For such a request to be served without touching memory, BOTH operands must
    already be resident.

    A fused request is a hit only when BOTH operands are already resident, so
    its hit rate is bounded by the PRODUCT of the two individual rates -- not
    their average, and not the better one. Capacity decides which side of that
    bound you are on:

        capacity 16 (below the working set)
            fused 0.0%   A 0.0%   B 87.5%   split 43.8%
        capacity 4096 (past it)
            fused 43.8%  A 50.0%  B 87.5%   split 68.8%

    and 0.500 x 0.875 = 0.4375 exactly, which is the point: above the working
    set the fused rate is the product, so it cannot exceed it however much
    storage is added. Splitting the streams reaches (50.0 + 87.5)/2 = 68.8%.

    Below the working set the fused rate collapses to zero rather than to some
    intermediate value, because the product then needs capacity for BOTH live
    sets simultaneously.

    `decode b1 (M=1)` is the honest exception: there is almost no reuse to
    recover under either scheme, consistent with the walk-order finding that at
    batch 1 there is nothing to cache.
    """

    shape: str
    n_m_tiles: int
    n_n_tiles: int
    # Capacity in k-groups. Two are reported because the fused rate depends on
    # it in a way that is easy to get wrong: it is 0% below the working set and
    # the product of the individual rates above it. Quoting one number without
    # the capacity would hide that.
    capacity: int
    fused_hit_rate: float
    split_a_hit_rate: float
    split_b_hit_rate: float
    split_saved: float

    @property
    def product_bound(self) -> float:
        """What the fused rate must equal when capacity is not the limit."""
        return self.split_a_hit_rate * self.split_b_hit_rate

    def as_dict(self) -> Dict[str, object]:
        return {
            "shape": self.shape, "n_m_tiles": self.n_m_tiles,
            "n_n_tiles": self.n_n_tiles, "capacity": self.capacity,
            "fused_hit_rate": self.fused_hit_rate,
            "split_a_hit_rate": self.split_a_hit_rate,
            "split_b_hit_rate": self.split_b_hit_rate,
            "split_saved": self.split_saved,
            "product_bound": self.product_bound,
        }


def _simulate(m_tiles: int, n_tiles: int, k: int, capacity: int,
              split: bool) -> tuple:
    """Count hits for an LRU scratchpad under a column-major tile walk.

    Deliberately small and exact rather than analytic: the point is the shape of
    the answer (0% versus ~97%), not a hit rate to three digits. `capacity` is
    in k-groups, the same budget for each operand.

    Column-major is used because it is the walk `tile_seq` now selects whenever
    m_tiles > 1 -- the case where reuse exists at all.
    """
    a_lru: List[tuple] = []
    b_lru: List[tuple] = []
    a_hit = b_hit = a_tot = b_tot = fused_hit = fused_tot = 0

    for nt in range(n_tiles):
        for mt in range(m_tiles):
            for kk in range(k):
                ka, kb = ("A", mt, kk), ("B", nt, kk)
                ah = ka in a_lru
                bh = kb in b_lru
                fused_tot += 1
                if ah and bh:
                    fused_hit += 1
                if split:
                    a_tot += 1
                    b_tot += 1
                    a_hit += ah
                    b_hit += bh
                for lst, key in ((a_lru, ka), (b_lru, kb)):
                    if key in lst:
                        lst.remove(key)
                    lst.append(key)
                    if len(lst) > capacity:
                        lst.pop(0)

    return fused_hit, fused_tot, a_hit, a_tot, b_hit, b_tot


def operand_reuse(k: int = 16, capacities=(16, 4096)) -> List[FusedReuse]:
    """Hit rates for the current fused request versus independent streams.

    Two capacities by default: one too small to hold the working set, one large
    enough to prove the fused rate is bounded by the PRODUCT of the individual
    rates rather than by storage.
    """
    out: List[FusedReuse] = []
    shapes = (("decode b1 (M=1)", 1, 2), ("prefill 1k (M=1024)", 8, 2),
              ("prefill 4k (M=4096)", 32, 2))
    for capacity in capacities:
        for name, m, n in shapes:
            fh, ft, ah, at, bh, bt = _simulate(m, n, k, capacity, split=True)
            out.append(FusedReuse(
                shape=name, n_m_tiles=m, n_n_tiles=n, capacity=capacity,
                fused_hit_rate=fh / ft if ft else 0.0,
                split_a_hit_rate=ah / at if at else 0.0,
                split_b_hit_rate=bh / bt if bt else 0.0,
                split_saved=(ah + bh) / (at + bt) if at else 0.0,
            ))
    return out


def main() -> int:
    print("=" * 76)
    print("Two-level memory design: roles, latency, and what is missing")
    print("=" * 76)

    print("\n-- 1. neither level is a cache --")
    for r in level_roles():
        print(f"\n  {r['level']}  ({r['capacity']})")
        print(f"    kind        {r['kind']}")
        print(f"    role        {r['role']}")
        print(f"    hard number {r['hard_number']}")
        print(f"    fails when  {r['fails_when']}")
        print(f"    hardware    {r['hardware']}")
    print("\n  A cache would have tags, associativity, and a replacement policy,")
    print("  and its misses would stall by an unpredictable amount. Neither")
    print("  level has any of that. Every transfer is a scheduled copy.")
    print("  This is a deliberate choice -- it is what makes the cycle model")
    print("  statically analysable -- and it moves the difficulty from the")
    print("  hardware into the scheduler.")

    print("\n-- 2. bandwidth-delay product: how much buffer a hop actually needs --")
    print(f"\n  {'hop':<14} {'latency':>9} {'rate':>10} {'in flight':>11} "
          f"{'have':>10} {'ratio':>8}")
    for b in latency_budget():
        print(f"  {b.name:<14} {b.latency_ns:>7.0f} ns "
              f"{b.rate_bytes_per_s / 1e9:>7.0f} GB/s "
              f"{b.in_flight_bytes / 1024:>8.0f} KB "
              f"{b.covered_by_bytes / 1024:>7.0f} KB "
              f"{b.coverage_ratio:>7.0f}x")
    dram_row = next(b for b in latency_budget() if "DRAM" in b.name)
    print("\n  Capacity is not what covers latency. "
          f"{dram_row.in_flight_bytes/1024:.0f} KB in flight keeps")
    print(f"  {dram_row.rate_bytes_per_s/1e9:.0f} GB/s busy; the 64 MB L2 is "
          f"there for *reuse and")
    print("  prefetch distance*, not for the delay itself.")
    print("\n  The L2->local margin is the narrower one: 14x, not the 197x it")
    print("  was at the LPDDR5X defaults. Still sufficient, but no longer")
    print("  something to assume away.")

    print("\n-- 3. the real risk: chunk time vs latency --")
    t = per_chunk_timing()
    print(f"\n  schedule        {t['chunks']} chunks")
    print(f"  DRAM per chunk  {t['dram_ns_per_chunk']:.0f} ns")
    print(f"  compute/chunk   {t['compute_ns_per_chunk']:.0f} ns")
    print(f"  bound by        {'DRAM' if t['dram_bound'] else 'compute'}")
    print(f"\n  The prefetch WINDOW is the time the array spends consuming one")
    print(f"  k-block: {t['kblock_ns']:.0f} ns. N_BUF=3 permits two k-blocks of")
    print(f"  lookahead, so {t['prefetch_ns_2buf']:.0f} ns of DRAM latency is hidden:")
    print(f"\n  {'DRAM latency':>13} {'vs window':>10}  verdict")
    for lat in (60, 100, 150, 200, 300, 400, 500):
        if lat <= t["prefetch_ns_2buf"]:
            v = "fully hidden at N_BUF=3"
        else:
            need = int(-(-lat // int(round(t["kblock_ns"])))) + 1
            v = f"EXPOSED -- N_BUF would need to be {need}"
        print(f"  {lat:>10} ns {lat / t['prefetch_ns_2buf']:>9.2f}x  {v}")
    print(f"\n  This section used to compare latency against `dram_cycles/chunks`")
    print(f"  -- {t['dram_ns_per_chunk']:.0f} ns, the layer's DRAM time averaged over every")
    print(f"  chunk. That is a throughput figure, not a per-refill window, and")
    print(f"  using it as one concluded that 60 ns of latency needed 11 buffers.")
    print(f"  The window is set by how fast the ARRAY consumes, not by how fast")
    print(f"  DRAM delivers on average.")

    print("\n-- 4. the request SHAPE caps the reuse, whatever the capacity --")
    print("\n  The chain asks for A and B as one fused pair: one cycle wants")
    print("  (base_a, k) and (base_b, k), and one response carries both. A fused")
    print("  request hits only if BOTH are already resident, so its rate is")
    print("  bounded by the PRODUCT of the individual rates.")
    print(f"\n  {'shape':<18} {'cap':>5} {'fused':>7} {'A':>7} {'B':>7} "
          f"{'A*B':>7} {'split':>7}")
    for r in operand_reuse():
        print(f"  {r.shape:<18} {r.capacity:>5} {r.fused_hit_rate:>6.1%} "
              f"{r.split_a_hit_rate:>6.1%} {r.split_b_hit_rate:>6.1%} "
              f"{r.product_bound:>6.1%} {r.split_saved:>6.1%}")
    print("\n  Above the working set `fused` equals `A*B` exactly, so no amount")
    print("  of storage lifts it: capacity cannot fix a product. Below the")
    print("  working set it collapses to zero, because the product then needs")
    print("  room for BOTH live sets at once.")
    print("\n  Splitting the two operands into independent streams is worth")
    print("  roughly a third more served requests at prefill, and it is a")
    print("  loader/interface change, not a bigger SRAM.")
    print("\n  At batch 1 there is nothing to recover under either scheme --")
    print("  consistent with docs/tile-seq.md: the walk order only matters")
    print("  once m_tiles > 1.")

    print("\n-- 5. what is missing --")
    print("\n  Latency is not in the model at all:")
    print("    grep -E 'sram_latency|l2_latency|mem_latency' model/  -> no matches")
    print("  Both levels have capacity and bandwidth; neither has a delay, a")
    print("  bank-conflict rate, or a prefetch depth. That is coherent only")
    print("  while the schedule is fully static, and it means the model cannot")
    print("  currently answer 'is the prefetch far enough ahead?'")
    print("\n  The L2 level has no RTL. tile_sram, the loader and the tile")
    print("  sequencer all simulate, but the memory they talk to is an abstract")
    print("  delayed model -- `mem_base_a`/`mem_base_b` are addresses into")
    print("  nothing. Before this design has a memory system rather than a")
    print("  memory budget, L2 needs: a bank/buffer structure, a prefetch")
    print("  engine, and an arbitration policy between 20-28 arrays.")
    print("\n  Section 4 says which of those comes first, and it is not the")
    print("  banks: the fused request shape caps reuse at A*B however much")
    print("  storage exists, so the interface has to change before a bigger")
    print("  scratchpad can pay for itself.")
    print("\n  The scheduler is the load-bearing component, not the SRAM. With")
    print("  no tags, an unpredictable access pattern is not a miss -- it is a")
    print("  stall with no hardware mechanism to recover from it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
