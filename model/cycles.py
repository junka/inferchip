"""Cycle-level model: one tiled array cluster + shared DRAM.

Purpose: replace the guessed utilisation in `streaming.py` with a number derived
from a concrete tiling. It separates four losses because they have different
fixes:

  edge    -- M or N not a multiple of the array side; idle PEs
  k_tail  -- K not a multiple of the K-block; idle cycles in the last block
  sram    -- local SRAM cannot feed 1 MAC/PE/cycle
  dram    -- the shared DRAM cannot keep the arrays fed

Chip-level structure (this matters):

    DRAM ──► shared L2 ──► each array's local SRAM ──► PEs
              (bytes read once per layer and broadcast)

Activations and weights are read from DRAM **once per layer** and shared across
all arrays. Counting them per-array inflates DRAM traffic by the array count and
manufactures a fake bandwidth wall — an easy and expensive mistake, which an
earlier revision of this file made.

Execution model per array (output-stationary, n-split across arrays):

    for n_tile:                      # array's column slice
        acc = 0
        for k_block:
            for m_tile:
                load A (128 x k_block), B (128 x k_block) from L2
                for k in k_block: acc += A[:,k] outer B[:,k]

Arrays run in parallel on disjoint column slices, so wall-clock compute is set
by the *slowest* balanced slice, not by the sum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

__all__ = [
    "ArrayConfig",
    "TileConfig",
    "LayerCycles",
    "LayerResult",
    "TilingReport",
    "model_layer",
    "model_layers",
    "report",
    "model_attention",
]


@dataclass(frozen=True)
class ArrayConfig:
    side: int = 128                 # 128 x 128 MACs
    clock_ghz: float = 1.5
    sram_bytes_per_cycle: float = 512.0   # local SRAM feed, bytes/clock
    local_sram_bytes: float = 256 * 1024
    # Shared across all arrays. 8.2 TB/s is the HBM4E design point; the
    # LPDDR5X figure of 256 GB/s was the default long after the decision moved,
    # which made every decode figure include a DRAM term that no longer binds.
    # model/gemv.py worked around it by computing its own ceiling, so the two
    # models disagreed -- gemv said "array-bound at 910", cycles.py said
    # "122,880 cycles, 91% DRAM stall" for the same layer. Fixed here rather
    # than worked around, because cycles.py is where every other number in the
    # project comes from.
    chip_dram_gbs: float = 8200.0
    l2_bytes: float = 64 * 1024 * 1024
    buffer_stages: int = 2
    # Whether intermediate activations stay in L2 between layers. A good
    # implementation fuses consecutive layers so a layer's output is the next
    # layer's input without a DRAM round trip. Turning this off models the
    # pessimistic case and roughly doubles video activation traffic.
    activations_resident: bool = True

    @property
    def macs(self) -> int:
        return self.side * self.side

    @property
    def cycles_per_second(self) -> float:
        return self.clock_ghz * 1e9


@dataclass(frozen=True)
class TileConfig:
    weight_bits: float = 8.0
    act_bits: float = 16.0
    accum_bits: float = 32.0
    k_block: int = 256
    # Reduction indices loaded per cycle (tile_sram's LD_WAYS). The first-block
    # fill costs k_block/ways per tile, so this directly buys latency.
    load_ways: int = 1

    @property
    def a_bpv(self) -> float:
        return self.act_bits / 8.0

    @property
    def b_bpv(self) -> float:
        return self.weight_bits / 8.0

    @property
    def c_bpv(self) -> float:
        """Bytes per output element *written to memory*.

        This is the activation precision, not the accumulator width: the fp32
        accumulator stays in the PEs and only the final result is stored. Using
        accum_bits here inflates DRAM traffic ~4x and manufactures a false
        bandwidth wall.
        """
        return self.act_bits / 8.0


@dataclass
class LayerCycles:
    useful_macs: int          # whole layer, all arrays
    compute_cycles: float     # wall-clock cycles on the slowest array
    edge_cycles: float
    k_tail_cycles: float
    sram_stall_cycles: float
    dram_stall_cycles: float
    total_cycles: float
    m_tiles: int
    n_tiles_per_array: int
    k_blocks: int
    dram_bytes: float
    pipeline_stall_cycles: float = 0.0
    output_drain_cycles: float = 0.0
    # First-block fill, exposed at the start of every tile. Measured in RTL;
    # it was missing from the model entirely. See model_layer.
    first_fill_cycles: float = 0.0

    @property
    def macs_per_cycle_chip(self) -> int:
        return 0  # filled by report; kept for typing clarity

    def utilisation(self, n_arrays: int, side: int) -> float:
        capacity = self.total_cycles * n_arrays * side * side
        return self.useful_macs / capacity if capacity else 0.0

    def losses(self, n_arrays: int, side: int) -> Dict[str, float]:
        """Disjoint shares of total cycles that sum to exactly 1.

        ``useful`` is the fraction of array-MAC-cycles doing real work; the four
        waste terms partition the rest. Verify with
        ``sum(losses().values()) == 1`` -- if it does not, the categories
        overlap and the dominant-loss claim becomes meaningless.
        """
        t = self.total_cycles or 1.0
        return {
            "useful": self.useful_macs / (t * n_arrays * side * side),
            "edge": self.edge_cycles / t,
            "k_tail": self.k_tail_cycles / t,
            "sram_stall": self.sram_stall_cycles / t,
            "pipeline": self.pipeline_stall_cycles / t,
            "first_fill": self.first_fill_cycles / t,
            "output_drain": self.output_drain_cycles / t,
            "dram_stall": self.dram_stall_cycles / t,
        }

    def dominant_loss(self, n_arrays: int, side: int) -> str:
        d = self.losses(n_arrays, side)
        waste = {k: v for k, v in d.items() if k != "useful"}
        worst = max(waste, key=lambda k: waste[k])
        return worst if waste[worst] > 0.02 else "none"


@dataclass
class LayerResult:
    name: str
    m: int
    k: int
    n: int
    cycles: LayerCycles
    seconds: float
    n_arrays: int
    side: int

    @property
    def utilisation(self) -> float:
        return self.cycles.utilisation(self.n_arrays, self.side)

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name, "m": self.m, "k": self.k, "n": self.n,
            "useful_macs": self.cycles.useful_macs,
            "compute_cycles": self.cycles.compute_cycles,
            "total_cycles": self.cycles.total_cycles,
            "seconds": self.seconds,
            "utilisation": self.utilisation,
            "dram_bytes": self.cycles.dram_bytes,
            "losses": self.cycles.losses(self.n_arrays, self.side),
            "dominant_loss": self.cycles.dominant_loss(self.n_arrays, self.side),
        }


@dataclass
class TilingReport:
    results: List[LayerResult]
    array: ArrayConfig
    n_arrays: int

    @property
    def total_useful_macs(self) -> int:
        return sum(r.cycles.useful_macs for r in self.results)

    @property
    def total_cycles(self) -> float:
        return sum(r.cycles.total_cycles for r in self.results)

    @property
    def total_seconds(self) -> float:
        return sum(r.seconds for r in self.results)

    @property
    def overall_utilisation(self) -> float:
        cap = self.total_cycles * self.n_arrays * self.array.side ** 2
        return self.total_useful_macs / cap if cap else 0.0

    def aggregate_losses(self) -> Dict[str, float]:
        t = self.total_cycles or 1.0
        return {
            "edge": sum(r.cycles.edge_cycles for r in self.results) / t,
            "k_tail": sum(r.cycles.k_tail_cycles for r in self.results) / t,
            "sram_stall": sum(r.cycles.sram_stall_cycles for r in self.results) / t,
            "pipeline": sum(r.cycles.pipeline_stall_cycles for r in self.results) / t,
            "output_drain": sum(r.cycles.output_drain_cycles for r in self.results) / t,
            "dram_stall": sum(r.cycles.dram_stall_cycles for r in self.results) / t,
        }

    def dominant_loss(self) -> str:
        d = self.aggregate_losses()
        worst = max(d, key=lambda k: d[k])
        return worst if d[worst] > 0.02 else "none"

    def as_dict(self) -> Dict[str, object]:
        return {
            "array": {"side": self.array.side, "clock_ghz": self.array.clock_ghz},
            "n_arrays": self.n_arrays,
            "overall_utilisation": self.overall_utilisation,
            "aggregate_losses": self.aggregate_losses(),
            "dominant_loss": self.dominant_loss(),
            "total_cycles": self.total_cycles,
            "total_seconds": self.total_seconds,
            "layers": [r.as_dict() for r in self.results],
        }


def model_layer(name: str, m: int, k: int, n: int,
                array: ArrayConfig, tile: TileConfig,
                n_arrays: int = 1, r_split: int = 1) -> LayerResult:
    """Closed-form cycles for one (M,K,N) GEMM across ``n_arrays`` parallel arrays.

    Arrays split the N dimension: array i owns columns i::n_arrays. Compute time
    is the slowest slice; DRAM traffic is chip-wide and counted once.

    ``r_split`` is the GEMV K-split: R rows of the array each take a different
    contiguous chunk of K, so the K-loop is R times shorter and a log2(R)
    reduction combines the partials. This is what ``tile_sram``'s R_SPLIT and
    ``gemv_reduce`` implement in RTL.

    It was missing here, which was a real gap: every number this module produces
    was R=1, while the design point's main workload (batch-1 decode) is a GEMV
    that exists to use the split. The R=2 figure in `next_step.py` came from
    `gemv.py`'s own formula and had never been reconciled with this model -- 
    which is why that row is labelled "if fed".
    """
    s = array.side
    r_split = max(1, r_split)
    n_local = math.ceil(n / max(n_arrays, 1))
    m_tiles = math.ceil(m / s)
    n_tiles = math.ceil(n_local / s)
    k_blocks = math.ceil(k / max(tile.k_block, 1))
    k_blk = max(tile.k_block, 1)

    # ---- compute on one array's slice ------------------------------------
    useful_macs_chip = m * k * n
    # A tile runs m_tiles*ceil(k/k_blk)*n_tiles k-block steps, each k_blk cycles
    # long, and each cycle does s*s MACs. That telescopes to padded MACs / s^2.
    padded_macs_local = (m_tiles * s) * (k_blocks * k_blk) * (n_tiles * s)
    compute_cycles = padded_macs_local / (s * s)
    # The K-split divides the k-loop across R row-groups, so the padded
    # execution shrinks by R. The fixed 2S-1 fill/drain is charged per tile
    # below and is NOT divided -- that asymmetry is why the split has
    # diminishing returns as tiles get shorter.
    if r_split > 1:
        # A K-split shortens the CONSUME side only. The loader still needs
        # K_BLOCK/LD_WAYS cycles to fill a k-block, so the split is clean only
        # while the load port is at least as wide as the split:
        #
        #     consume per k-block = K_BLOCK / r_split
        #     fill    per k-block = K_BLOCK / load_ways
        #
        # With load_ways < r_split the layer becomes LOAD-bound and the
        # effective k-loop is the fill time, not the compute time. Charging
        # only the division would report a saving the hardware cannot reach.
        #
        # Measured in RTL (sim/test_probe_tmp, S=8 K_BLOCK=32 N_KB=3):
        #   R=1 W=1  147 cycles
        #   R=2 W=1  130   (starve=31: load-bound, as predicted)
        #   R=2 W=2   83   (starve=0)
        effective_split = min(r_split, max(1, tile.load_ways))
        compute_cycles = compute_cycles / effective_split

    # Padding waste decomposes exactly into three disjoint pieces:
    #   edge (M-pad + N-pad, computed over the *unpadded* K)
    #   k_tail (K-pad, computed over the padded M and N)
    m_pad = (m_tiles * s - m) * k * n_local
    n_pad = (m_tiles * s) * k * (n_tiles * s - n_local)
    edge_cycles = (m_pad + n_pad) / (s * s)
    k_tail_cycles = (m_tiles * s) * (k_blocks * k_blk - k) * (n_tiles * s) / (s * s)

    # ---- local SRAM feed -------------------------------------------------
    bytes_per_cycle = s * (tile.a_bpv + tile.b_bpv)
    # A credit-limited port delivers PORT_BYTES every clock continuously, so a
    # *stream* of steps settles at the fractional rate DEMAND/PORT even when that
    # is not an integer: at 96/64 the hardware runs 31 steps in 46 clocks.
    # The ceil() form is wrong and was briefly adopted: it came from a port with
    # an unterminated refill that banked a free burst while idle, which made
    # ratio-3 look exact. Only the *first* step is quantised (it must wait for a
    # full burst); amortised over a reduction of hundreds of steps that start-up
    # cost is below the model's resolution, so the continuous ratio is the
    # honest term.
    sram_ratio = max(1.0, bytes_per_cycle / max(array.sram_bytes_per_cycle, 1e-9))
    sram_stall = compute_cycles * (sram_ratio - 1.0)
    compute_cycles += sram_stall

    # ---- systolic pipeline fill/drain ------------------------------------
    # A 128x128 output-stationary array needs 2*side-1 cycles to fill before the
    # first useful MAC and as many to drain. Across a run of k_blocks, the
    # fill of block i+1 overlaps the drain of block i, so only the first fill
    # and last drain are exposed *per tile*. This is small for long K but
    # significant when K is short (attention!) or tiles are numerous.
    tiles_per_array = m_tiles * n_tiles
    pipeline_stall = tiles_per_array * (2 * s - 1)
    compute_cycles += pipeline_stall

    # ---- first-block fill, per tile (MEASURED, previously missing) --------
    # The array cannot begin until k-block 0 is complete: l2_chain waits for
    # kb_ready[0], which the loader raises after K_BLOCK/ways load cycles. That
    # fill is fully exposed at the start of EVERY tile, because each tile is a
    # fresh reduction that must reload from k=0.
    #
    # This term was absent and its absence is not small. Measured in RTL
    # (make sim-tiles) at two layer sizes:
    #
    #   M=8  N=16  4 tiles: model 172, RTL 254  -> 20.5 cycles/tile extra
    #   M=16 N=32 16 tiles: model 688, RTL 1022 -> 20.9 cycles/tile extra
    #
    # Of that ~20.5, K_BLOCK=16 is this fill and the rest is drain sequencing
    # (charged separately below). The gap is identical per tile at both sizes,
    # so it is a fixed per-tile cost rather than a scaling error -- which is
    # what made it findable.
    #
    # It matters most where tiles are NUMEROUS and SHORT, i.e. short-K layers
    # (attention). At the main design point (S=128, K_BLOCK=256, N_KB=20) a
    # tile is ~5400 cycles and the fill is 5%, so the term is small there --
    # but the model is used for attention too, where it is not.
    #
    # `ways` is the load width; LD_WAYS=2 halves this and is the reason the wide
    # port exists.
    ways = max(1, tile.load_ways)
    first_fill = tiles_per_array * (k_blk / ways)
    compute_cycles += first_fill

    # ---- output drain -----------------------------------------------------
    # Results leave the array one row per cycle (acc_drain.sv), so each S x S
    # output tile costs S cycles. Measured choice: one value/cycle would cost
    # S^2 = 128x more, and exposing the whole S*S*32 bus would be 64 KB of
    # unroutable wires at S=128.
    output_drain_cycles = tiles_per_array * s
    compute_cycles += output_drain_cycles

    # ---- chip-wide DRAM traffic -----------------------------------------
    # A read once per n_tile group per array-slice set, but shared via L2 so the
    # chip reads it once per layer; B likewise once; C written once.
    if m * k * tile.a_bpv <= array.l2_bytes:
        a_bytes = m * k * tile.a_bpv            # fits: read once
    else:
        # Must re-stream A for each pass over N. With N split across arrays and
        # L2 holding one n-strip, the chip re-reads A ceil(n_local/s) times.
        a_bytes = m * k * tile.a_bpv * max(1, n_tiles)

    if k * tile.b_bpv * n_local <= array.l2_bytes:
        b_bytes = k * n * tile.b_bpv            # whole weight set, once
    else:
        b_bytes = k * n * tile.b_bpv * max(1, m_tiles)

    c_bytes = m * n * tile.c_bpv
    if array.activations_resident:
        # Only the layer's own input and output cross the DRAM boundary if they
        # fit in L2; otherwise they round-trip.
        act_fits = max(m * k * tile.a_bpv, m * n * tile.c_bpv) <= array.l2_bytes
        dram_bytes = b_bytes + (0.0 if act_fits else a_bytes + c_bytes)
        if not act_fits:
            dram_bytes += a_bytes + c_bytes
    else:
        dram_bytes = a_bytes + b_bytes + c_bytes

    dram_per_cycle = array.chip_dram_gbs * 1e9 / array.cycles_per_second
    dram_cycles = dram_bytes / max(dram_per_cycle, 1e-9)

    # ---- load/compute overlap -------------------------------------------
    # The previous form was
    #     overlap = compute * (stages - 1);  dram_stall = dram - overlap
    # which is dimensionally wrong: the amount of DRAM time you can hide
    # depends on how much you can *buffer*, not on how long the compute runs.
    # It also let total fall below dram_cycles -- at stages=3 a layer "finished"
    # in 429k cycles while DRAM still needed 461k to deliver its bytes, which
    # is impossible at any buffer depth.
    #
    # The correct bound is two-sided: a layer cannot complete before either its
    # compute is done or its bytes have arrived, so
    #     total >= max(compute, dram)
    # and buffering only removes the *pipeline fill* -- the load of the first
    # `stages-1` chunks, which happens before there is anything to compute.
    # With one buffer nothing overlaps at all.
    chunks = max(1, m_tiles * n_tiles * k_blocks)
    if array.buffer_stages <= 1:
        # One buffer: load, compute, load, compute. Nothing hides.
        total = compute_cycles + dram_cycles
    else:
        # Deep enough to stream: DRAM runs concurrently with compute. Two things
        # can then be the critical path. Either the bytes take longer (total =
        # dram, and the fill is already inside that), or compute does -- but
        # compute cannot start until the first chunk lands, so it pays a
        # one-chunk fill that DRAM does not.
        # Deeper buffering must never HURT. The previous form added
        # `dram/chunks * (stages-1)` unconditionally, so totals rose
        # 449211 -> 449220 -> 449230 as stages went 2 -> 3 -> 4: once the
        # arrays are the critical path, extra prefetch depth is simply unused
        # and cannot cost cycles.
        #
        # What the fill actually costs is the part of it NOT hidden behind
        # compute. With `stages` buffers the pipeline can run `stages-1` chunks
        # of DRAM time ahead; the exposed part is whatever exceeds the mismatch
        # between the two rates, and it is bounded by the finite number of
        # chunks in the layer.
        fill = dram_cycles / chunks * (array.buffer_stages - 1)
        hidable = max(0.0, compute_cycles - dram_cycles)
        total = max(compute_cycles + max(0.0, fill - hidable), dram_cycles)
    dram_stall = max(0.0, total - compute_cycles)

    cyc = LayerCycles(
        useful_macs=useful_macs_chip, compute_cycles=compute_cycles,
        edge_cycles=edge_cycles, k_tail_cycles=k_tail_cycles,
        sram_stall_cycles=sram_stall, dram_stall_cycles=dram_stall,
        total_cycles=total, m_tiles=m_tiles, n_tiles_per_array=n_tiles,
        k_blocks=k_blocks, dram_bytes=dram_bytes,
        pipeline_stall_cycles=pipeline_stall,
        output_drain_cycles=output_drain_cycles,
        first_fill_cycles=first_fill,
    )
    return LayerResult(name=name, m=m, k=k, n=n, cycles=cyc,
                       seconds=total / array.cycles_per_second,
                       n_arrays=n_arrays, side=s)


def model_layers(layers, array: "ArrayConfig | None" = None,
                 tile: "TileConfig | None" = None,
                 n_arrays: int = 1) -> TilingReport:
    array = ArrayConfig() if array is None else array
    tile = TileConfig() if tile is None else tile
    results = [model_layer(l.name, l.m, l.k, l.n, array, tile, n_arrays)
               for l in layers]
    return TilingReport(results=results, array=array, n_arrays=n_arrays)


def report(name: str, layers, array=None, tile=None,
           n_arrays: int = 1) -> Dict[str, object]:
    r = model_layers(layers, array, tile, n_arrays)
    d = r.as_dict()
    d["name"] = name
    return d


def model_attention(name: str, seq: int, d_model: int, n_heads: int,
                    head_dim: int, array: "ArrayConfig | None" = None,
                    tile: "TileConfig | None" = None,
                    n_arrays: int = 1, causal: bool = False) -> LayerResult:
    """Attention as two GEMMs per head: QK^T and AV.

    Attention is a genuine efficiency trap on a systolic array: the reduction
    dimension is ``head_dim`` (128), which is *shorter than the K-block* (256),
    so half of every K-block is padding. It also has small N per head, so
    heads must be batched to fill the array. Both effects are invisible to a
    FLOP-counting model and are exactly what this model exists to expose.

    ``causal`` halves the useful work but does not halve the cycles: a triangular
    tile pattern still runs full tiles on the diagonal.
    """
    array = ArrayConfig() if array is None else array
    tile = TileConfig() if tile is None else tile

    qk = model_layer(f"{name}.qk", seq, head_dim, seq * n_heads, array, tile, n_arrays)
    av = model_layer(f"{name}.av", seq, seq, head_dim * n_heads, array, tile, n_arrays)

    if causal:
        # Ideal would halve; real tiling keeps full diagonal tiles, so the
        # saving is (n_tiles+1)/(2*n_tiles) of the work at tile granularity.
        n_tiles = math.ceil(seq / array.side)
        factor = (n_tiles + 1) / (2 * n_tiles)
        for r in (qk, av):
            r.cycles.useful_macs *= factor
            r.cycles.total_cycles *= factor
            r.seconds *= factor

    cyc = LayerCycles(
        useful_macs=qk.cycles.useful_macs + av.cycles.useful_macs,
        compute_cycles=qk.cycles.compute_cycles + av.cycles.compute_cycles,
        edge_cycles=qk.cycles.edge_cycles + av.cycles.edge_cycles,
        k_tail_cycles=qk.cycles.k_tail_cycles + av.cycles.k_tail_cycles,
        sram_stall_cycles=qk.cycles.sram_stall_cycles + av.cycles.sram_stall_cycles,
        dram_stall_cycles=qk.cycles.dram_stall_cycles + av.cycles.dram_stall_cycles,
        total_cycles=qk.cycles.total_cycles + av.cycles.total_cycles,
        m_tiles=qk.cycles.m_tiles, n_tiles_per_array=qk.cycles.n_tiles_per_array,
        k_blocks=qk.cycles.k_blocks,
        dram_bytes=qk.cycles.dram_bytes + av.cycles.dram_bytes,
    )
    return LayerResult(name=name, m=seq, k=d_model, n=d_model, cycles=cyc,
                       seconds=cyc.total_cycles / array.cycles_per_second,
                       n_arrays=n_arrays, side=array.side)
