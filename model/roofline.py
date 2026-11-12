"""Roofline analysis and hardware budget for the target workloads.

Answers the three questions that must be settled before any RTL exists:

  1. How much memory does the model need at each precision?  (does it fit?)
  2. Is each phase compute-bound or bandwidth-bound?        (what to optimise?)
  3. What TOPS / bandwidth do we need to hit a latency goal? (the spec targets)

All bandwidth numbers are decimal (GB/s = 1e9 B/s), all compute is TOPS =
1e12 MAC/s *2. Keep that convention everywhere or the budget table will lie.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .workload import DiTWorkload, LLMWorkload, Layer

__all__ = [
    "MemoryBudget",
    "DesignPoint",
    "model_memory",
    "roofline",
    "phase_analysis",
    "required_hardware",
    "recommend",
]

GB = 1e9
TOPS = 1e12


@dataclass
class MemoryBudget:
    """Bytes to hold a model, broken down by what dominates."""

    weights: float
    kv_cache: float
    activations: float
    total: float
    bytes_per_param: float

    def as_gb(self) -> Dict[str, float]:
        return {
            "weights_GB": self.weights / GB,
            "kv_cache_GB": self.kv_cache / GB,
            "activations_GB": self.activations / GB,
            "total_GB": self.total / GB,
            "bytes_per_param": self.bytes_per_param,
        }


def model_memory(llm: LLMWorkload, weight_bits: float, kv_bits: float,
                 act_bits: float = 16.0, ctx: "int | None" = None,
                 batch: "int | None" = None) -> MemoryBudget:
    """Memory footprint of the LLM at a given precision mix."""
    params = llm.total_params()
    weights = params * weight_bits / 8.0
    kv = llm.kv_bytes(bits=kv_bits, ctx=ctx, batch=batch)
    # Rough activation high-water mark: largest prefill chunk * d_model * a few
    # buffers (qkv, mlp hidden), fp16-ish, times a small working-set factor.
    c = llm.cfg
    act_elems = llm.prefill_tokens * c.d_model * 4
    activations = act_elems * act_bits / 8.0 * 2
    total = weights + kv + activations
    return MemoryBudget(weights, kv, activations, total, weight_bits / 8.0)


def roofline(layers: List[Layer], weight_bits: float, act_bits: float = 16.0,
             peak_tops: float = 1.0, peak_bw_gbs: float = 1.0,
             sram_bytes: float = 0.0) -> Dict[str, float]:
    """Roofline position of a group of layers.

    Returns FLOPs, AI (arithmetic intensity, FLOP/byte) and the achieved fraction
    of peak for a machine with (peak_tops, peak_bw_gbs).
    """
    flops = sum(l.flops for l in layers)
    # Bytes moved at minimum: weights once + activations in and out.
    wbytes = sum(l.weight_params for l in layers) * weight_bits / 8.0
    abytes = sum(l.m * (l.k + l.n) for l in layers) * act_bits / 8.0
    bytes_moved = max(wbytes + abytes, 1.0)
    ai = flops / bytes_moved

    ridge = peak_tops * TOPS / (peak_bw_gbs * GB)   # FLOP/byte at the knee
    if ai >= ridge:
        achieved = peak_tops * TOPS
        bound = "compute"
    else:
        achieved = ai * peak_bw_gbs * GB
        bound = "bandwidth"

    return {
        "flops": flops,
        "bytes": bytes_moved,
        "arithmetic_intensity": ai,
        "ridge_point": ridge,
        "bound": bound,
        "time_s": flops / achieved if achieved > 0 else float("inf"),
        "utilization": min(1.0, ai / ridge) if ridge > 0 else 0.0,
    }


def phase_analysis(llm: LLMWorkload, weight_bits: float, act_bits: float = 16.0,
                   peak_tops: float = 1.0, peak_bw_gbs: float = 1.0) -> Dict[str, Dict[str, float]]:
    """Side-by-side decode vs prefill roofline."""
    dec = roofline(llm.decode_layers(), weight_bits, act_bits, peak_tops, peak_bw_gbs)
    pre = roofline(llm.prefill_layers(), weight_bits, act_bits, peak_tops, peak_bw_gbs)
    dec["attention_flops"] = 2 * (llm.batch * llm.ctx * llm.cfg.n_layers
                                  * llm.cfg.n_kv_heads * llm.cfg.head_dim) * 2
    pre["attention_flops"] = llm.prefill_attention_flops()
    return {"decode": dec, "prefill": pre}


@dataclass
class DesignPoint:
    """A candidate hardware configuration and whether it meets the targets."""

    name: str
    peak_tops: float          # dense INT8-equivalent TOPS
    peak_bw_gbs: float
    sram_mb: float
    process: str
    efficiency: float = 0.35  # realistic fraction of peak on real kernels

    def effective_tops(self) -> float:
        return self.peak_tops * self.efficiency

    def effective_bw(self) -> float:
        # ~70% of peak DRAM bandwidth is achievable in a real system.
        return self.peak_bw_gbs * 0.7

    def decode_tok_per_s(self, llm: LLMWorkload, weight_bits: float) -> float:
        """Bandwidth-limited decode: every token streams the active weights."""
        active_bytes = llm.active_params() * weight_bits / 8.0
        return self.effective_bw() * GB / active_bytes

    def prefill_time_s(self, llm: LLMWorkload, weight_bits: float) -> float:
        layers = llm.prefill_layers()
        flops = sum(l.flops for l in layers) + llm.prefill_attention_flops()
        return flops / (self.effective_tops() * TOPS)

    def image_time_s(self, dit: DiTWorkload, weight_bits: float) -> float:
        flops = dit.per_image_flops()
        return flops / (self.effective_tops() * TOPS)


def required_hardware(llm: LLMWorkload, weight_bits: float,
                      target_tok_per_s: float = 30.0) -> Tuple[float, float]:
    """Minimum (bandwidth GB/s, TOPS) for a decode throughput target."""
    active_bytes = llm.active_params() * weight_bits / 8.0
    bw = active_bytes * target_tok_per_s / 0.7 / GB
    # Assume decode wants to be ~30% compute-limited headroom for prefill.
    tops = required_tops_for(llm, weight_bits, target_tok_per_s * 10)
    return bw, tops


def required_tops_for(llm: LLMWorkload, weight_bits: float, tok_per_s: float) -> float:
    """TOPS needed to sustain ``tok_per_s`` tokens/s (compute side, 35% eff)."""
    flops_per_tok = sum(l.flops for l in llm.decode_layers())
    return flops_per_tok * tok_per_s / 0.35 / TOPS


def working_set_bytes(llm: LLMWorkload, act_bits: float = 16.0, stages: int = 2,
                      tile_tokens: int = 256) -> float:
    """SRAM *floor*: one tile of the largest block, with pipelining.

    You do NOT size SRAM from the KV cache or the model total, and you do not
    hold a whole prefill chunk on-die either.  A block processes ``tile_tokens``
    rows at a time; the live set is that tile's activations in and out, plus the
    weight tile being streamed, times the pipeline depth.

    This is the *lower bound* — the amount below which the array cannot be fed.
    Real designs carry several times this to buffer streamed weights, absorb
    MoE expert scatter, and hold KV slices. See ``recommended_sram_mb``.
    """
    c = llm.cfg
    tile = min(tile_tokens, llm.prefill_tokens)
    act = tile * c.d_model * 2 * act_bits / 8.0
    wtile = tile * c.d_model * 0.5                    # fp4 weight tile
    kv = tile * c.n_kv_heads * c.head_dim * 2 * 1.0   # int8 KV slice
    return (act + wtile + kv) * stages


def recommended_sram_mb(llm: LLMWorkload, tile_tokens: int = 256) -> float:
    """Practical SRAM budget: floor x a buffering factor, clamped to sense.

    The multipliers account for: weight double-buffering across pipeline stages
    (x2), expert-gather scatter buffers (x2), and a KV slice for the current
    tile. 64-128 MB is the sane band for this class of part; 10 MB cannot hide
    DRAM latency, 512 MB is unaffordable area.
    """
    floor_mb = working_set_bytes(llm, tile_tokens=tile_tokens) / 1e6
    practical = floor_mb * 8.0
    return min(max(practical, 64.0), 128.0)


def recommend(llm: LLMWorkload, dit: DiTWorkload,
              weight_bits: float = 4.0,
              target_decode_tps: float = 40.0,
              target_image_s: float = 3.0) -> Dict[str, object]:
    """Compute the minimum spec, then propose a design point with margin."""
    bw_need, tops_need = required_hardware(llm, weight_bits, target_decode_tps)
    dit_tops = dit.per_image_flops() / target_image_s / TOPS / 0.30

    # Memory: weights stream from DRAM; size SRAM from the working set.
    mem = model_memory(llm, weight_bits, kv_bits=8)
    kv_gb = llm.kv_bytes(bits=8) / GB
    ws_mb = working_set_bytes(llm) / 1e6
    rec_sram_mb = recommended_sram_mb(llm)

    required_tops = max(tops_need, dit_tops)
    point = DesignPoint(
        name="D1",
        peak_tops=round(required_tops * 1.6, 1),
        peak_bw_gbs=round(bw_need * 1.5, 0),
        sram_mb=rec_sram_mb,
        process="N5/N4",
    )
    return {
        "required_bandwidth_gbs": bw_need,
        "required_tops": required_tops,
        "decode_limited_target": target_decode_tps,
        "memory_8bit_kv": mem.as_gb(),
        "kv_cache_gb": kv_gb,
        "working_set_floor_mb": ws_mb,
        "recommended_sram_mb": rec_sram_mb,
        "design_point": point,
        "design_decode_tps": point.decode_tok_per_s(llm, weight_bits),
        "design_prefill_s": point.prefill_time_s(llm, weight_bits),
        "design_image_s": point.image_time_s(dit, weight_bits),
    }
