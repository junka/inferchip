"""L2 read-bandwidth model: the constraint `area_power.py` does not charge for.

`docs/cost.md` sized L2 by **capacity** (64 MB, 5% of die) and concluded SRAM was
cheap. Stage 2b's RTL showed the binding quantity is **read bandwidth**: one
128x128 array consumes 2*S = 256 bytes per cycle during compute. This module
turns that into a chip-level requirement plus power, so the cost model stops
understating it.

Three effects decide the number, and together they span ~16x:

  1. **A is broadcast** (``broadcast_a``). Every array in a pass reads the same
     activation tile, so A crosses L2 once, not once per array. Counting it
     per-array inflates traffic ~1.9x. The same mistake appeared in an early
     revision of `model/cycles.py`.
  2. **B is held across M-tiles** (``cache_weights``). A weight slice is reused
     for every M-tile in the pass; if the array's local SRAM holds it, the slice
     is fetched once per pass rather than once per tile. Largest single win.
  3. **K-block size** trades local SRAM against L2 traffic (see
     ``sweep_weight_slice``).

Area is reported as a **range**, not a point. The storage term is calibrated
(`sram_um2_per_bit`), but port and crossbar area need synthesis to pin down; a
fabricated constant would look precise and be wrong. `l2_area_band()` gives the
defensible band and says why.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig, sram_area_mm2

__all__ = [
    "L2Bandwidth",
    "l2_bandwidth",
    "l2_power_w",
    "l2_area_band",
    "l2_costing",
    "sweep_weight_slice",
]

# Energy per bit moved from L2 into the array network: bank read + wiring +
# repeaters + local-SRAM write. Published L2-class figures are 0.2-0.6 pJ/bit
# depending on distance; 0.35 is the midpoint and is used everywhere below.
L2_PJ_PER_BIT = 0.35


@dataclass
class L2Bandwidth:
    n_arrays: int
    side: int
    k_block: int
    m_tokens: int
    bytes_per_cycle: float
    tb_per_s: float
    power_w: float
    weight_slice_kb: float
    weight_slice_fits_local: bool
    m_tiles: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "n_arrays": self.n_arrays, "side": self.side,
            "k_block": self.k_block, "m_tokens": self.m_tokens,
            "bytes_per_cycle": self.bytes_per_cycle,
            "tb_per_s": self.tb_per_s, "power_w": self.power_w,
            "weight_slice_kb": self.weight_slice_kb,
            "weight_slice_fits_local": self.weight_slice_fits_local,
            "m_tiles": self.m_tiles,
        }


def l2_bandwidth(n_arrays: int = 20, side: int = 128, k_block: int = 256,
                 m_tokens: int = 1560, clock_ghz: float = 1.5,
                 local_sram_bytes: float = 256 * 1024,
                 weight_bits: float = 4.0, act_bits: float = 8.0,
                 broadcast_a: bool = True,
                 cache_weights: "bool | None" = None,
                 pj_per_bit: float = L2_PJ_PER_BIT) -> L2Bandwidth:
    """L2 read bandwidth to keep ``n_arrays`` fed.

    ``cache_weights=None`` decides automatically: cache if the per-array weight
    slice fits in the array's local SRAM.
    """
    sb = side * k_block
    a_bytes = sb * act_bits / 8.0
    b_bytes = sb * weight_bits / 8.0
    # ---- the period a k-block is delivered in ---------------------------
    # This used to be `k_block + 2*side - 1`, which is the cost of a k-block
    # that pays a full systolic fill AND drain. The feeder does not: buffers
    # are triple-buffered so k-block i+1's fill overlaps k-block i's drain, and
    # only the FIRST fill and LAST drain of a tile are exposed. That is the
    # gapless reduction `rtl/tile_sram.sv` implements and `docs/rtl-layer.md`
    # derives -- one tile costs `N_KB*k_block + 2*side - 1`, not
    # `N_KB*(k_block + 2*side - 1)`.
    #
    # At S=128, k_block=256 the difference is exactly 2x, and it made this
    # function report HALF the rate the interconnect must actually carry:
    #
    #   serialised period (old): 511 ->  962 B/cycle
    #   gapless period (RTL):    256 -> 1920 B/cycle
    #
    # The RTL cross-check (S=8, K_BLOCK=32, N_KB=3, one tile, R=1, LD_WAYS=1):
    #
    #   measured                            147
    #   gapless  N_KB*k_block + 2S-1        111
    #   + first-block fill (K_BLOCK/ways)    32  = 143
    #   + sequencer handshake                 4  = 147
    #
    # so the measured cost per k-block is k_block plus the fill/drain amortised
    # over the whole tile -- NOT k_block + 2S-1 per k-block, which would have
    # predicted 141 for the reduction alone and 173 with the fill.
    #
    # `tile_period` is kept as a name because callers and docs refer to it, but
    # it is now the steady-state per-k-block period.
    tile_period = k_block
    m_tiles = max(1, -(-m_tokens // side))

    if cache_weights is None:
        cache_weights = b_bytes <= local_sram_bytes

    a_total = a_bytes * (1 if broadcast_a else n_arrays)
    b_total = n_arrays * b_bytes / (m_tiles if cache_weights else 1)

    per_cycle = (a_total + b_total) / tile_period
    tb = per_cycle * clock_ghz * 1e9 / 1e12
    return L2Bandwidth(
        n_arrays=n_arrays, side=side, k_block=k_block, m_tokens=m_tokens,
        bytes_per_cycle=per_cycle, tb_per_s=tb,
        power_w=tb * 1e12 * 8 * pj_per_bit * 1e-12,
        weight_slice_kb=b_bytes / 1024.0,
        weight_slice_fits_local=cache_weights, m_tiles=m_tiles,
    )


def l2_power_w(bytes_per_cycle: float, clock_ghz: float = 1.5,
               pj_per_bit: float = L2_PJ_PER_BIT) -> float:
    tb = bytes_per_cycle * clock_ghz * 1e9 / 1e12
    return tb * 1e12 * 8 * pj_per_bit * 1e-12


def l2_area_band(capacity_mb: float = 64.0,
                 cfg: "ChipConfig | None" = None) -> Dict[str, float]:
    """L2+network area as a *band*, split into what is known and what is not.

    ``storage_mm2`` is calibrated and trustworthy. ``network_mm2`` covers ports,
    crossbar and repeaters; it needs synthesis and is given as a band derived
    from comparable parts (L2 + its network is 15-25% of a large NPU die).

    Returned as low/high so downstream cost models can propagate the uncertainty
    instead of quoting a single made-up number.
    """
    cfg = ChipConfig() if cfg is None else cfg
    storage = sram_area_mm2(cfg, capacity_mb)
    # Band from A100/H100-class parts: L2 plus its interconnect is 15-25% of die.
    # Scale to our storage so the band tracks capacity.
    return {
        "storage_mm2": storage,
        "network_low_mm2": 0.55 * storage,    # well-banked, modest port count
        "network_high_mm2": 1.60 * storage,   # high port count / wide crossbar
        "total_low_mm2": storage * 1.55,
        "total_high_mm2": storage * 2.60,
        "capacity_mb": capacity_mb,
    }


def l2_costing(n_arrays: int = 20, side: int = 128, k_block: int = 256,
               capacity_mb: float = 64.0, clock_ghz: float = 1.5,
               local_sram_bytes: float = 256 * 1024) -> Dict[str, object]:
    """End-to-end L2 costing for both weight-caching models."""
    out: Dict[str, object] = {}
    for cache in (True, False):
        bw = l2_bandwidth(n_arrays, side, k_block, clock_ghz=clock_ghz,
                          local_sram_bytes=local_sram_bytes,
                          cache_weights=cache)
        out["cached" if cache else "uncached"] = {
            "bandwidth": bw.as_dict(),
            "area_band": l2_area_band(capacity_mb),
            "power_w": bw.power_w,
        }
    return out


def sweep_weight_slice(n_arrays: int = 20, side: int = 128,
                       k_blocks=(64, 128, 256, 512, 1024)) -> List[Dict[str, object]]:
    """Local-SRAM weight slice vs L2 requirement, across K-block sizes."""
    rows = []
    for kb in k_blocks:
        bw = l2_bandwidth(n_arrays, side, kb)
        need = side * kb * 0.5      # fp4 weights
        rows.append({
            "k_block": kb,
            "weight_slice_kb": need / 1024.0,
            "cached": bw.weight_slice_fits_local,
            "bytes_per_cycle": bw.bytes_per_cycle,
            "tb_per_s": bw.tb_per_s,
            "power_w": bw.power_w,
        })
    return rows
