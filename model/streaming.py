"""Real-time (streaming) video generation feasibility.

The question this answers: *can the part emit frames at N pixel-fps while
generating, and if not, how far off is it?*

Streaming is a much harsher constraint than rendering a clip offline, for three
reasons that must all be modelled:

  1. Output rate, not total work. A 30 fps stream is a 33 ms budget per *pixel*
     frame. After the VAE's temporal compression (typically 4x) that is a 133 ms
     budget per *latent* frame.
  2. Diffusion steps multiply everything. Each latent frame needs ``steps``
     network evaluations, so per-frame cost is
     ``steps x (linear + spatial attention + temporal attention)``.
  3. Temporal attention can only see the past. A streaming model uses causal
     attention over a bounded window; an unbounded history makes the cost grow
     without limit and no amount of silicon fixes it.

This is why real-time video is a *few-step distillation* problem before it is a
silicon problem: at 50 steps the compute requirement is ~100x what any single
die can deliver, at 1-2 steps it lands in range.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .roofline import GB, TOPS
from .workload import VideoDiTWorkload, build_video_dit

__all__ = [
    "StreamBudget",
    "per_latent_frame_flops",
    "stream_requirement",
    "latency_to_first_frame",
    "streaming_levers",
    "reachable_at_steps",
    "step_count_frontier",
    "MAX_POWER_W",
    "RETICLE_MM2",
    "max_single_die_tops",
]


# Sustained power ceiling the package can hold (from docs/cost.md: 154 W TDP).
MAX_POWER_W = 150.0


@dataclass
class StreamBudget:
    """Hardware needed to sustain a streaming rate, and whether it fits."""

    pixel_fps: float
    latent_fps: float
    steps: int
    flops_per_latent_frame: int
    effective_tops: float          # sustained throughput required
    peak_tops: float               # at the design's utilisation
    mac_power_w: float
    total_power_w: float
    bandwidth_gbs: float
    within_power: bool
    avg_frame_ms: float            # wall-clock per pixel frame

    def as_dict(self) -> Dict[str, object]:
        return {
            "pixel_fps": self.pixel_fps,
            "latent_fps": self.latent_fps,
            "steps": self.steps,
            "flops_per_latent_frame": self.flops_per_latent_frame,
            "effective_tops": self.effective_tops,
            "peak_tops": self.peak_tops,
            "mac_power_w": self.mac_power_w,
            "total_power_w": self.total_power_w,
            "bandwidth_gbs": self.bandwidth_gbs,
            "within_power": self.within_power,
            "avg_frame_ms": self.avg_frame_ms,
        }


def per_latent_frame_flops(vid: VideoDiTWorkload, steps: int = 1,
                           temporal_window: int = 8,
                           temporal_mode: str = "factorized") -> Dict[str, int]:
    """FLOPs to produce ONE latent frame, split by source.

    Only the causal past is visible, so temporal attention is bounded by
    ``temporal_window`` latent frames.

    ``temporal_mode`` matters enormously and is easy to get wrong:

      "factorized" -- each token attends to the SAME spatial position across the
                      last ``window`` frames. Pairs = HW * window. This is what
                      real video DiTs do; cost is negligible.
      "window"     -- each token attends to ALL spatial positions in the last
                      ``window`` frames. Pairs = HW * (window * HW). 600x more
                      expensive at window=8, HW=1560, and not what the workload
                      model means by "windowed".
    """
    c = vid.cfg
    d = c.d_model
    HW = vid.frame_tokens

    # linear layers: qkv + o + mlp(gate,up,down) per token, per block
    per_token = 2 * (3 * d * d + d * d + 2 * d * c.ffn_dim + c.ffn_dim * d)
    linear = per_token * c.depth * HW

    # spatial attention: HW x HW pairs, QK^T + AV, 2 products x 2*d per pair
    spatial = 4 * d * c.depth * HW * HW

    if temporal_mode == "factorized":
        pairs = HW * temporal_window
    elif temporal_mode == "window":
        pairs = HW * (temporal_window * HW)
    else:
        raise ValueError(f"unknown temporal_mode {temporal_mode!r}")
    temporal = 4 * d * c.depth * pairs

    total = linear + spatial + temporal
    return {
        "linear": linear * steps,
        "spatial_attn": spatial * steps,
        "temporal_attn": temporal * steps,
        "total": total * steps,
        "per_step": total,
    }


def stream_requirement(vid: VideoDiTWorkload, pixel_fps: float = 30.0,
                       steps: int = 1, temporal_window: int = 8,
                       utilisation: float = 0.60,
                       weight_bits: float = 4.0,
                       overhead_w: float = 36.0,
                       w_per_eff_tops: float = 0.16,
                       temporal_mode: str = "factorized") -> StreamBudget:
    """What hardware sustains ``pixel_fps``, and does it fit the power budget?

    ``pixel_fps`` is the rate the *display* consumes. The VAE emits latent
    frames at ``pixel_fps / vae_temporal``, which is what the network must keep
    up with.

    ``utilisation`` defaults to 0.60, NOT the 0.30 used for LLM decode. The
    distinction matters: 0.30 is a bandwidth-bound GEMV number, while a video
    frame is a large GEMM (M = 1560 tokens per frame) that keeps the array fed.
    Using the decode number here would overstate the array by 2x.
    """
    latent_fps = pixel_fps / vid.cfg.vae_temporal
    per = per_latent_frame_flops(vid, steps, temporal_window, temporal_mode)["total"]

    eff_tops = per * latent_fps / TOPS
    peak_tops = eff_tops / utilisation
    mac_power = eff_tops * w_per_eff_tops

    # Weights are re-read once per step for every latent frame produced.
    bytes_per_latent_frame = vid.params() * weight_bits / 8.0 * steps
    bw = bytes_per_latent_frame * latent_fps / GB  # GB/s

    return StreamBudget(
        pixel_fps=pixel_fps,
        latent_fps=latent_fps,
        steps=steps,
        flops_per_latent_frame=per,
        effective_tops=eff_tops,
        peak_tops=peak_tops,
        mac_power_w=mac_power,
        total_power_w=mac_power + overhead_w,
        bandwidth_gbs=bw,
        within_power=(mac_power + overhead_w) <= MAX_POWER_W,
        avg_frame_ms=1000.0 / pixel_fps,
    )


def latency_to_first_frame(vid: VideoDiTWorkload, steps: int = 1,
                           warmup_latent_frames: int = 1,
                           temporal_window: int = 8,
                           throughput_tops: float = 411.0,
                           temporal_mode: str = "factorized") -> Dict[str, float]:
    """Time from prompt to the first displayed frame.

    Streaming still has to *start*: the first latent frame needs ``steps``
    evaluations plus the temporal window priming (if the architecture needs
    real past frames rather than zero-padding), plus VAE decode.
    """
    per = per_latent_frame_flops(vid, steps, temporal_window, temporal_mode)["total"]
    frames = max(1, warmup_latent_frames)
    compute_s = per * frames / (throughput_tops * TOPS)
    vae_s = 0.05  # 3D VAE decode of one chunk, order-of-magnitude
    return {
        "compute_s": compute_s,
        "vae_decode_s": vae_s,
        "first_frame_s": compute_s + vae_s,
        "warmup_latent_frames": frames,
    }


def streaming_levers(vid: "VideoDiTWorkload | None" = None,
                     pixel_fps: float = 30.0) -> List[Dict[str, object]]:
    """Every published-quality knob, costed for a 30 fps stream."""
    vid = build_video_dit() if vid is None else vid
    rows: List[Dict[str, object]] = []

    configs = [
        ("1 step, temporal window 8", 1, 8, vid),
        ("2 steps, window 8", 2, 8, vid),
        ("4 steps, window 8", 4, 8, vid),
        ("1 step, window 4 (≈same, see doc)", 1, 4, vid),
        ("1 step, 720p (2.1x tokens)", 1, 8, build_video_dit(width=1280, height=720)),
        ("1 step, smaller 6.5B", 1, 8,
         build_video_dit(d_model=4096, depth=32, ffn_dim=11008)),
        ("2 steps, 15 fps output", 2, 8, vid),
    ]
    for name, steps, win, model in configs:
        fps = 15.0 if "15 fps" in name else pixel_fps
        b = stream_requirement(model, fps, steps, win)
        rows.append({
            "name": name,
            "pixel_fps": fps,
            "eff_tops": b.effective_tops,
            "peak_tops": b.peak_tops,
            "mac_w": b.mac_power_w,
            "total_w": b.total_power_w,
            "within_power": b.within_power,
            "vs_current": b.peak_tops / 1372.0,
        })
    return rows


# Single-die limits that no amount of engineering removes.
RETICLE_MM2 = 858.0          # N5 reticle field, ~26 x 33 mm
FABRIC_DENSITY = 5.0         # TOPS/mm^2 of fabric, calibrated in area_power
FABRIC_AREA_SHARE = 0.76     # fabric fraction of die (area_power baseline)


def max_single_die_tops(die_mm2: float = RETICLE_MM2) -> float:
    """Hard ceiling on one die's TOPS: the reticle field.

    Solved by bisection on the real area model rather than assuming the whole
    reticle is fabric. The non-fabric blocks (SRAM, control, PHYs, misc,
    whitespace) take ~25% of the die, so the naive
    ``reticle x share x density`` understates the ceiling.

    This is a lithography limit, not a cost or thermal one. A 20-step 30 fps
    stream exceeds it several times over.
    """
    from .area_power import ChipConfig, area_estimate
    lo, hi = 100.0, 20000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if area_estimate(ChipConfig(peak_tops=mid)).die_mm2_padded <= die_mm2:
            lo = mid
        else:
            hi = mid
    return lo


def reachable_at_steps(vid: "VideoDiTWorkload | None" = None,
                       steps: int = 20, pixel_fps: float = 30.0,
                       utilisation: float = 0.60,
                       w_per_eff_tops: float = 0.16,
                       power_budget_w: float = MAX_POWER_W) -> Dict[str, object]:
    """What a given step count actually requires, and how it fails.

    Reports the requirement, the shortfall against both the power budget and
    the reticle limit, and the die count a multi-die build would need. This is
    the function that answers "I want N steps" honestly.
    """
    vid = build_video_dit() if vid is None else vid
    b = stream_requirement(vid, pixel_fps, steps, utilisation=utilisation,
                           w_per_eff_tops=w_per_eff_tops)
    die_ceiling = max_single_die_tops()
    n_dies = -(-int(b.peak_tops) // int(die_ceiling))
    return {
        "steps": steps,
        "pixel_fps": pixel_fps,
        "peak_tops": b.peak_tops,
        "mac_power_w": b.mac_power_w,
        "total_power_w": b.total_power_w,
        "bandwidth_gbs": b.bandwidth_gbs,
        "within_power": b.total_power_w <= power_budget_w,
        "power_shortfall_x": b.total_power_w / power_budget_w,
        "reticle_ceiling_tops": die_ceiling,
        "dies_needed": n_dies,
        "fits_one_die": b.peak_tops <= die_ceiling,
    }


def step_count_frontier(vid: "VideoDiTWorkload | None" = None,
                        pixel_fps: float = 30.0,
                        power_budget_w: float = MAX_POWER_W,
                        steps_list=(1, 2, 4, 8, 12, 20, 28, 50),
                        utilisation: float = 0.60) -> List[Dict[str, object]]:
    """Max steps sustainable at a given fps, for each resolution/model combo.

    The frontier is what tells you whether a step target is a tuning problem
    (shave the model, raise utilisation) or a category change (multi-die,
    higher power, lower resolution).
    """
    vid = build_video_dit() if vid is None else vid
    rows: List[Dict[str, object]] = []
    for st in steps_list:
        r = reachable_at_steps(vid, st, pixel_fps, utilisation=utilisation,
                               power_budget_w=power_budget_w)
        rows.append(r)
    return rows
