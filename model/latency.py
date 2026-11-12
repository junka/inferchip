"""Image-generation latency vs cost, bounded by a power budget.

Answers one question: *given a sustained power ceiling, how fast can this part
generate a 1024^2 image, and what does each second cost?*

Three things must hold simultaneously, and whichever is tightest sets the time:

  1. compute      t >= FLOPs / (effective TOPS)
  2. DRAM traffic t >= bytes / (bandwidth x efficiency)
  3. power        P(effective TOPS, bandwidth) <= budget

The DRAM term is the one that surprises people. A diffusion transformer at 28
steps re-reads its whole weight set once per step: 11.5B params x 28 = 322 GB
per image at FP8. No SRAM holds 11.5 GB, so this traffic is unavoidable at
batch 1 and it dominates. Batching amortises the weights (one read serves N
images) but not the FLOPs, so the bound flips from bandwidth to compute as
batch grows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig, N5, area_estimate, power_estimate
from .roofline import GB, TOPS
from .workload import DiTWorkload, build_dit

__all__ = [
    "dit_traffic",
    "Latency",
    "evaluate",
    "time_to_target",
    "levers",
    "fixed_overhead_w",
    "power_limited_compute_cost",
]


def dit_traffic(dit: DiTWorkload, weight_bits: float = 8.0, batch: int = 1) -> Dict[str, float]:
    """DRAM bytes for one image, split into weight and activation traffic.

    Weights are re-read every denoising step because they do not fit on-die.
    At batch B they are re-read once and shared across B images.
    """
    steps = dit.cfg.steps
    weight_bytes = dit.params() * weight_bits / 8.0 * steps / max(batch, 1)
    S = dit.joint_tokens
    blocks = dit.cfg.depth_double + dit.cfg.depth_single
    # fp16 activations in/out per block, plus attention score matrices (fp16)
    act_per_step = (2 * S * dit.cfg.d_model * blocks + 2 * S * S * blocks) * 2
    act_bytes = act_per_step * steps
    return {
        "weight_bytes": weight_bytes,
        "activation_bytes": act_bytes,
        "total_bytes": weight_bytes + act_bytes,
        "flops": dit.per_image_flops(),
        "steps": steps,
    }


@dataclass
class Latency:
    image_s: float
    t_compute: float
    t_bandwidth: float
    bound: str
    effective_tops: float
    bandwidth_gbs: float
    power_w: float
    within_budget: bool

    def as_dict(self) -> Dict[str, object]:
        return {
            "image_s": self.image_s,
            "t_compute": self.t_compute,
            "t_bandwidth": self.t_bandwidth,
            "bound": self.bound,
            "effective_tops": self.effective_tops,
            "power_w": self.power_w,
            "within_budget": self.within_budget,
        }


def evaluate(cfg: ChipConfig, dit: "DiTWorkload | None" = None,
             weight_bits: float = 8.0, batch: int = 1,
             power_budget_w: "float | None" = None,
             bw_efficiency: float = 0.70) -> Latency:
    """Evaluate image latency for a concrete chip config."""
    dit = build_dit() if dit is None else dit
    tr = dit_traffic(dit, weight_bits, batch)
    eff = cfg.util_sustained
    eff_tops = cfg.peak_tops * eff
    bw = cfg.bw_gbs * bw_efficiency

    t_comp = tr["flops"] / (eff_tops * TOPS)
    t_bw = tr["total_bytes"] / (bw * GB)
    image_s = max(t_comp, t_bw)

    # Power at the utilisation needed to sustain this rate. If bandwidth-bound,
    # the array is idling, so charge only the compute actually used.
    achieved_tops = min(eff_tops, tr["flops"] / image_s / TOPS)
    util = achieved_tops / cfg.peak_tops
    a = area_estimate(cfg)
    p = power_estimate(cfg, util, a.die_mm2_padded).total_w

    return Latency(
        image_s=image_s, t_compute=t_comp, t_bandwidth=t_bw,
        bound="compute" if t_comp >= t_bw else "bandwidth",
        effective_tops=eff_tops, bandwidth_gbs=cfg.bw_gbs,
        power_w=p,
        within_budget=(power_budget_w is None) or (p <= power_budget_w),
    )


def fixed_overhead_w(cfg: "ChipConfig | None" = None) -> float:
    """Power drawn even with the arrays idle: DRAM, PHY, PCIe, leakage.

    This is the number that makes a 300 W part unable to spend 300 W on MACs.
    """
    cfg = ChipConfig() if cfg is None else cfg
    a = area_estimate(cfg)
    return power_estimate(cfg, 0.0, a.die_mm2_padded).total_w


def power_limited_compute_cost(cfg: "ChipConfig | None" = None,
                               power_budget_w: float = 300.0) -> float:
    """W of compute power available once the fixed overhead is paid."""
    return max(0.0, power_budget_w - fixed_overhead_w(cfg))


def time_to_target(target_s: float, dit: "DiTWorkload | None" = None,
                   weight_bits: float = 8.0, batch: int = 1,
                   efficiency: "float | None" = None,
                   bw_efficiency: float = 0.70) -> Dict[str, float]:
    """Peak TOPS and GB/s both required to reach ``target_s``.

    Both are computed so you can see which one hurts: they are independent
    constraints and you must satisfy the larger of each pair.

    ``efficiency`` defaults to the same ``ChipConfig.util_sustained`` that
    ``evaluate`` charges, so the inverse and the forward model cannot disagree.
    """
    dit = build_dit() if dit is None else dit
    eff = ChipConfig().util_sustained if efficiency is None else efficiency
    tr = dit_traffic(dit, weight_bits, batch)
    peak_tops = tr["flops"] / target_s / eff / TOPS
    bw_gbs = tr["total_bytes"] / target_s / bw_efficiency / GB
    return {
        "target_s": target_s,
        "efficiency": eff,
        "required_peak_tops": peak_tops,
        "required_bandwidth_gbs": bw_gbs,
        "required_compute_power_w": peak_tops * eff * N5.e_mac_pj / 2.0,
    }


def levers(dit: "DiTWorkload | None" = None, power_budget_w: float = 300.0,
           base_tops: float = 1372.0, base_bw: float = 256.0) -> List[Dict[str, object]]:
    """The ways to make image generation faster, each costed.

    FLOP-reduction levers (fewer steps, lower precision) help only when the
    part is compute-bound. When it is bandwidth-bound they help only through
    the bytes they save. This function reports both effects so the lever you
    pick is the one that actually binds.
    """
    dit = build_dit() if dit is None else dit
    out: List[Dict[str, object]] = []

    def row(name, tops, bw, wbits, batch=1, steps=None):
        d = dit
        if steps is not None:
            from copy import deepcopy
            d = deepcopy(dit)
            d.cfg.steps = steps
        cfg = ChipConfig(peak_tops=tops, bw_gbs=bw)
        lat = evaluate(cfg, d, wbits, batch, power_budget_w)
        out.append({"name": name, **lat.as_dict(),
                    "die_mm2": area_estimate(cfg).die_mm2_padded})

    row("baseline (fp8, batch 1)", base_tops, base_bw, 8)
    row("fp4 DiT weights", base_tops, base_bw, 4)
    row("512 GB/s DRAM", base_tops, 512, 8)
    row("fp4 + 512 GB/s", base_tops, 512, 4)
    row("batch 4 (amortise weights)", base_tops, base_bw, 8, batch=4)
    row("fp4 + batch 4", base_tops, base_bw, 4, batch=4)
    row("distilled 16 steps", base_tops, base_bw, 8, steps=16)
    row("fp4 + 16 steps", base_tops, base_bw, 4, steps=16)
    return out
