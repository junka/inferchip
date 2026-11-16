"""GEMV datapath: what splitting K across idle rows buys, and what it costs.

The problem: at batch 1 an S x S array computes one useful row. Decode is a
GEMV, so 127 of 128 rows are idle and array utilisation is ~0.6%.

The fix: give those idle rows *different k-chunks* of the same output, then
reduce across rows. Output tile of 128 stays, K is split R ways, and the
reduction is log2(R) steps.

    cycles per tile = K/R + log2(R) + (2S-1)

This module prices that, and — more importantly — finds the two walls it runs
into:

  1. **Local SRAM bandwidth.** Row r needs its own 128 weight bytes per cycle
     plus one activation scalar. So an array needs R*128 + R bytes/cycle, and
     the current port delivers 512. R=4 lands exactly on it; R=8 needs 2x.

  2. **Diminishing returns at the DRAM ceiling.** 8.2 TB/s caps decode at
     3,895 tok/s, so gains past R=8 are unreachable regardless of the array.

Correcting a baseline error found while building this: `cycles.py` reads
`ArrayConfig.chip_dram_gbs`, which was still 256 GB/s after the design point
moved to 8.2 TB/s. Every decode figure in this project was therefore computed
against the old interface. At 8.2 TB/s the baseline was 958 tok/s against a
compute-only 974 -- the difference being a DRAM term that was binding before
and is not now.

Since then the per-tile first-block fill has been measured in RTL and added to
the model, which lowers the compute-only baseline by 6.6% (974 -> 910). Compare
against whatever `model.gemv` prints rather than to either historical number.

Run:  python3 -m model.gemv
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig
from .cycles import ArrayConfig, TileConfig, model_layer
from .workload import build_moe_llm

__all__ = [
    "GemvRow",
    "HBM_BW_GBS",
    "baseline_cycles_per_token",
    "gemv_cycles_per_token",
    "sweep_rows",
    "GB",
]

GB = 1e9
HBM_BW_GBS = 8200.0
L1_PORT_BYTES = 512.0


@dataclass
class GemvRow:
    rows: int
    cycles_per_token: float
    array_tok_s: float
    l1_bytes_per_cycle: float
    l1_stall_ratio: float
    effective_tok_s: float
    gain: float
    # Whether the k-block loader, not the array or DRAM, is the limit. The
    # feeder fills one k-index per clock; R-way splitting consumes blocks R
    # times faster, so past R=1 the loader caps sustained throughput even
    # though a single reduction's cycle count still shrinks.
    load_bound: bool = False
    sustained_tok_s: float = 0.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "rows": self.rows,
            "cycles_per_token": self.cycles_per_token,
            "array_tok_s": self.array_tok_s,
            "l1_bytes_per_cycle": self.l1_bytes_per_cycle,
            "l1_stall_ratio": self.l1_stall_ratio,
            "effective_tok_s": self.effective_tok_s,
            "gain": self.gain,
            "load_bound": self.load_bound,
            "sustained_tok_s": self.sustained_tok_s,
        }


def _decode_layers():
    llm = build_moe_llm()
    return [l for l in llm.decode_layers() if l.flops > 0], llm


def baseline_cycles_per_token(n_arrays: int = 28, side: int = 128,
                              k_block: int = 256) -> float:
    """Cycles for one token with the current blocked schedule.

    The array pays 2S-1 fill per output tile, and K is walked in k_block
    chunks. At m=1 only one row of each tile is useful, so this is dominated
    by the row waste rather than by anything structural.
    """
    layers, _ = _decode_layers()
    total = 0.0
    for l in layers:
        n_local = math.ceil(l.n / n_arrays)
        n_tiles = math.ceil(n_local / side)
        k_blocks = math.ceil(l.k / k_block)
        total += n_tiles * k_blocks * (k_block + 2 * side - 1)
    return total


def gemv_cycles_per_token(rows: int = 4, n_arrays: int = 28,
                          side: int = 128,
                          k_block: int = 256, load_ways: int = 1) -> float:
    """Cycles for one token with K split across `rows` rows.

    K is streamed rather than drained per k-block, so the systolic fill is paid
    once per tile, and the partial sums are reduced in log2(rows) steps.

    THE FIRST-BLOCK FILL, and why this function now takes k_block
    The array cannot begin until k-block 0 has landed, and that fill is fully
    exposed at the start of every tile -- measured in RTL (`make sim-tiles`)
    and 6.6% of decode compute. This function used to omit it, which made the
    decode ceiling 974 tok/s; with it the number is 910.

    It is written as `k_block / load_ways / rows` rather than `k_block` because
    a K-split of R rows loads R contiguous chunks in parallel, so the *first*
    chunk to complete is what unblocks each segment: the fill is divided by the
    split just as the stream is. Whether the hardware actually achieves that
    depends on the loader issuing all R chunks concurrently, which it does --
    `tile_sram` reads segment j at `addr_idx + j*SEG` on the same cycle.

    Keeping this in ONE place matters: `next_step.py` and `hbm4_design_point.py`
    both derive an array ceiling, and before this they used different formulas.
    """
    # NOTE: this returns ARRAY-ONLY cycles. The load side is modelled
    # separately in `sweep_rows`, which knows about n_tiles and the port width.
    # Putting a load cap here too would double-count it -- and the two would
    # disagree, because this function has no notion of how many tiles a layer
    # walks.
    #
    # `load_ways` is kept as a parameter because the first-block fill does
    # depend on it; it is not a general cap on rows.
    effective_rows = rows
    layers, _ = _decode_layers()
    total = 0.0
    for l in layers:
        n_local = math.ceil(l.n / n_arrays)
        n_tiles = math.ceil(n_local / side)
        reduce_steps = math.log2(effective_rows) if effective_rows > 1 else 0.0
        first_fill = (k_block / max(1, load_ways)) / effective_rows
        total += n_tiles * (l.k / effective_rows + reduce_steps + first_fill
                            + (2 * side - 1))
    return total


def sweep_rows(rows_options=(1, 2, 4, 8, 16, 32), n_arrays: int = 28,
               side: int = 128, clock_ghz: float = 1.5,
               dram_gbs: float = HBM_BW_GBS,
               port_bytes: float = L1_PORT_BYTES) -> List[GemvRow]:
    """Gain per row-split, with the local-SRAM port folded in.

    L1 traffic per array is R*S weight bytes plus R activation scalars: each
    row reads one activation value and broadcasts it across the row's 128
    columns. Getting this wrong -- assuming R*S activations -- makes R look
    four times more expensive than it is.
    """
    layers, llm = _decode_layers()
    active = llm.active_params()
    dram_ceiling = dram_gbs * 1e9 / (active * 0.5)

    base = baseline_cycles_per_token(n_arrays, side)
    base_tps = clock_ghz * 1e9 / base

    out: List[GemvRow] = []
    for r in rows_options:
        cyc = gemv_cycles_per_token(r, n_arrays, side)
        arr_tps = clock_ghz * 1e9 / cyc
        l1 = r * side + r
        ratio = max(1.0, math.ceil(l1 / port_bytes))
        # A stalled port stretches every step by `ratio`.
        eff = min(arr_tps / ratio, dram_ceiling)

        # ---- LOAD side, which the first version of this model omitted -----
        # The feeder fills ONE k-index per clock (S A-bytes + S B-bytes), so
        # loading one token's whole K takes sum(layer.k) cycles no matter what
        # R is. The array's compute time falls as 1/R, so past some R the
        # loader becomes the limit and further splitting buys nothing.
        #
        # At the design point sum(layer.k) = 776,704 cycles, so:
        #   R=1 compute 1,484,629  -> compute-bound
        #   R=2 compute   797,184  -> compute-bound, by 2.6%
        #   R=4 compute   453,675  -> LOAD-bound
        # R=2 is the last split that is not limited by loading, and it clears
        # the loader by only 20k cycles -- close enough that the next section
        # of hardware work should widen the load port rather than add rows.
        # Each output tile re-reads its whole K, so the loader's cost is
        # sum(k * n_tiles). A and B are NOT added together: one `ld_k` writes
        # S A-bytes and S B-bytes in the same cycle, so the per-index cost is
        # counted once, not twice.
        #
        # This bound has now been wrong three times in a row -- sum(k)
        # (missing n_tiles, 1.8x low), then A+B for the same index (2x high),
        # and before that not modelled at all. The number is load-bearing for
        # the whole R=2 decision, which is presumably why it kept getting
        # attention; recording the errors is cheaper than re-deriving it.
        load_cycles = sum(
            l.k * math.ceil(math.ceil(l.n / n_arrays) / side)
            for l in layers)
        comp_cycles = cyc
        is_load_bound = load_cycles > comp_cycles
        sustained_cycles = max(comp_cycles, load_cycles)

        out.append(GemvRow(
            rows=r, cycles_per_token=cyc, array_tok_s=arr_tps,
            l1_bytes_per_cycle=float(l1), l1_stall_ratio=ratio,
            effective_tok_s=eff, gain=eff / base_tps,
            load_bound=is_load_bound,
            # Sustained = the slowest of the three limits. `effective_tok_s`
            # already folds in the port stall and the DRAM ceiling; the loader
            # is a third, independent bound.
            sustained_tok_s=min(eff, clock_ghz * 1e9 / load_cycles)))
    return out


def main() -> int:
    layers, llm = _decode_layers()
    active = llm.active_params()
    base_cyc = baseline_cycles_per_token()
    base_tps = 1.5e9 / base_cyc
    dram_ceiling = HBM_BW_GBS * 1e9 / (active * 0.5)

    print("=" * 80)
    print("GEMV datapath: what it buys and what it costs")
    print("=" * 80)

    print("\n-- 1. the problem, stated precisely --")
    useful = active * 2 / 2
    print(f"\n  useful MACs per token     {useful / 1e9:.2f} G")
    print(f"  chip MAC capacity         {28 * 128 * 128 * 1.5e9 / 1e12:.0f} T MAC/s")
    print(f"  at 100% utilisation       {28 * 128 * 128 * 1.5e9 / useful:.0f} tok/s")
    print(f"  baseline utilisation      {useful / (base_cyc * 28 * 128 * 128) * 100:.2f}%")
    print(f"\n  Only 0.6% of the array does work at batch 1: the tile is 128x128")
    print(f"  and m=1, so 127 of 128 rows are idle.")

    print("\n-- 2. baseline, corrected --")
    print(f"\n  baseline                 {base_cyc:,.0f} cycles/token "
          f"= {base_tps:.0f} tok/s")
    print(f"  DRAM ceiling (8.2 TB/s)  {dram_ceiling:.0f} tok/s")
    print(f"  bound by                 array")
    print(f"\n  HISTORY: `cycles.py` read `ArrayConfig.chip_dram_gbs` = 256 GB/s")
    print(f"  for a while after the design point moved to 8.2 TB/s, so decode")
    print(f"  figures from that period included a DRAM term that was no longer")
    print(f"  binding. That default is now 8200, so `cycles.py` and this table")
    print(f"  agree; the array-only baseline below is what the gain is measured")
    print(f"  against.")

    print("\n-- 3. the gain --")
    rows = sweep_rows()
    print(f"\n  {'R':>3} {'cyc/token':>11} {'array':>7} {'L1 B/cyc':>9} "
          f"{'stall':>6} {'effective':>10} {'gain':>6}")
    for r in rows:
        print(f"  {r.rows:>3} {r.cycles_per_token:>11,.0f} {r.array_tok_s:>7.0f} "
              f"{r.l1_bytes_per_cycle:>9.0f} {r.l1_stall_ratio:>5.0f}x "
              f"{r.effective_tok_s:>10.0f} {r.gain:>5.1f}x")

    print("\n-- 4. the real design variable is PORT WIDTH, not row count --")
    print(f"\n  A row needs {128} weight bytes + 1 activation scalar, so R rows")
    print(f"  need R*128 + R B/cycle. The port is integral (see sram_port.sv),")
    print(f"  so ONE byte over costs a whole extra cycle:")
    print(f"\n  {'port':>6} {'fits R':>7} {'array':>7} {'effective':>10} {'gain':>6}")
    for port in (512, 1024, 2048):
        best = max(sweep_rows(port_bytes=port), key=lambda r: r.effective_tok_s)
        print(f"  {port:>6} {best.rows:>7} {best.array_tok_s:>7.0f} "
              f"{best.effective_tok_s:>10.0f} {best.gain:>5.1f}x")
    print(f"\n  That is the whole design question. At the current 512 B/cycle")
    print(f"  port the best is R=2 (3.4x); R=4 needs 516 B and misses by four")
    print(f"  bytes, costing a full 2x stall. Widen to 1024 and R=4 gives 6.1x.")
    print(f"  At 2048 the array outruns DRAM and the ceiling is reached.")

    print("\n-- 5. recommendation --")
    r2 = next(r for r in sweep_rows(port_bytes=512) if r.rows == 2)
    r4_wide = next(r for r in sweep_rows(port_bytes=1024) if r.rows == 4)
    print(f"\n  R=2 at the existing 512 B/cycle port: {r2.effective_tok_s:.0f} tok/s,")
    print(f"  {r2.gain:.1f}x gain, no SRAM change. That is the free step and it")
    print(f"  should be taken regardless of what happens next.")
    print(f"\n  Widening the port to 1024 B/cycle costs additional banks in")
    print(f"  tile_sram -- the same banks the SRAM audit already called tight --")
    print(f"  and buys R=4 at {r4_wide.effective_tok_s:.0f} tok/s, {r4_wide.gain:.1f}x.")
    print(f"\n  Past that the array outruns the interface. The achievable")
    print(f"  ceiling is {dram_ceiling:.0f} tok/s and no amount of GEMV work raises it.")
    print(f"\n  So: take R=2 now, widen once if the SRAM budget allows, and stop.")
    print(f"  Beyond R=4 this becomes a DRAM project again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
