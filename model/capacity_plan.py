"""Device DRAM capacity decision: 128 GB, and what it does and does not unlock.

Decided 2026-11-12: provisional 128 GB, to be revisited when larger-model
support is designed. This module records why 128 GB is a clean point and, more
importantly, what it does *not* buy.

The key distinction that this module exists to make:

    capacity   -> can the weights fit?
    bandwidth  -> can we read them, per token?

They are separate walls and they are hit at different model sizes. Raising
device memory to 128 GB moves the first wall far out and leaves the second
exactly where it was. Decode reads the active parameter set once per token, so

    tokens/s  =  DRAM bandwidth / active bytes per token

and that number does not care how much room is left on the die.

128 GB happens to be the largest capacity the *current* pin count can hold: a
JEDEC LPDDR5X channel tops out at 32 GB, and the part has four channels. So the
choice costs no new pins and no new PHY area. Going to 129 GB would force a
fifth channel -- that is the boundary this decision sits on.

Run:  python3 -m model.capacity_plan
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .device_memory import LPDDR_CHANNEL_GBPS, LPDDR_MAX_GB_PER_CHANNEL
from .workload import build_moe_llm

__all__ = [
    "DECIDED_GB",
    "CAPACITY_PER_CHANNEL_GB",
    "model_fit",
    "decode_rate",
    "context_ceiling",
    "larger_model_table",
    "GB",
]

GB = 1e9

DECIDED_GB = 128.0
CAPACITY_PER_CHANNEL_GB = LPDDR_MAX_GB_PER_CHANNEL
# The current interface is 256-bit = 4 channels, chosen for bandwidth.
CURRENT_CHANNELS = 4


@dataclass
class ModelFit:
    name: str
    total_params_b: float
    active_params_b: float
    weight_bits: float
    fits: bool
    tok_per_s: float

    @property
    def usable(self) -> str:
        if self.tok_per_s >= 20:
            return "yes"
        if self.tok_per_s >= 8:
            return "marginal"
        return "no"


def decode_rate(active_params_b: float, weight_bits: float = 4.0,
                dram_gbs: float = 256.0) -> float:
    """Tokens/s from bandwidth alone.

    This is the ceiling, not a prediction: it assumes every byte of the active
    parameter set is read exactly once per token and nothing else consumes
    bandwidth. Real rates are lower.
    """
    bytes_per_token = active_params_b * 1e9 * weight_bits / 8.0
    return dram_gbs * GB / bytes_per_token


def model_fit(total_params_b: float, active_params_b: float,
              weight_bits: float = 4.0, capacity_gb: float = DECIDED_GB,
              dram_gbs: float = 256.0, name: str = "") -> ModelFit:
    fits = total_params_b * 1e9 * weight_bits / 8.0 / GB <= capacity_gb
    return ModelFit(
        name=name or f"{total_params_b:.0f}B",
        total_params_b=total_params_b,
        active_params_b=active_params_b,
        weight_bits=weight_bits,
        fits=fits,
        tok_per_s=decode_rate(active_params_b, weight_bits, dram_gbs),
    )


def context_ceiling(weight_bits: float = 8.0,
                    capacity_gb: float = DECIDED_GB,
                    kv_bits: float = 8.0,
                    dram_gbs: float = 256.0) -> List[Dict[str, object]]:
    """How much context 128 GB buys after the weights take their share.

    Also reports the decode rate, because long context has a second cost that
    is easy to forget: attention reads the whole KV cache every token, so a
    large cache slows every model down as it fills.
    """
    llm = build_moe_llm()
    weight_gb = llm.total_params() * weight_bits / 8.0 / GB
    kv_gb_per_token = llm.kv_bytes(bits=kv_bits) / 8192 / GB
    room = capacity_gb - weight_gb

    rows = []
    for ctx in (8192, 32768, 131072, 262144, 524288, 1048576):
        kv = kv_gb_per_token * ctx
        fits = kv <= room
        # Attention cost per token grows with context: KV read is part of the
        # per-token bandwidth bill.
        kv_bytes_per_token = kv * GB
        total_per_token = (llm.active_params() * weight_bits / 8.0
                           + kv_bytes_per_token)
        rows.append({
            "ctx": ctx,
            "kv_gb": kv,
            "weights_gb": weight_gb,
            "total_gb": weight_gb + kv,
            "fits": fits,
            "tok_per_s": dram_gbs * GB / total_per_token,
        })
    return rows


def larger_model_table(capacity_gb: float = DECIDED_GB,
                       dram_gbs: float = 256.0,
                       weight_bits: float = 4.0) -> List[Dict[str, object]]:
    """Dense vs MoE at increasing size: the wall that capacity does not move.

    Dense models read every parameter per token, so decode rate falls as
    ``1/params``. MoE reads only the active set, so rate stays flat while the
    model grows. That is the only regime where more than 128 GB is useful
    rather than merely occupied.
    """
    cases = [
        ("38B MoE (this design)", 38.2, 4.21),
        ("70B dense", 70.0, 70.0),
        ("70B MoE", 70.0, 12.0),
        ("128B dense", 128.0, 128.0),
        ("128B MoE", 128.0, 20.0),
        ("256B MoE", 256.0, 20.0),
        ("400B MoE", 400.0, 20.0),
        ("400B dense", 400.0, 400.0),
    ]
    out = []
    for name, tot, act in cases:
        f = model_fit(tot, act, weight_bits, capacity_gb, dram_gbs, name)
        out.append({
            "name": f.name,
            "total_b": f.total_params_b,
            "active_b": f.active_params_b,
            "fits": f.fits,
            "tok_per_s": f.tok_per_s,
            "usable": f.usable,
            "kind": "MoE" if act < tot * 0.9 else "dense",
        })
    return out


def expert_access_pattern(weight_bits: float = 4.0,
                          block_bytes: float = 1024.0) -> Dict[str, object]:
    """MoE expert granularity: the byte count is not the whole bandwidth story.

    `decode_rate` counts active *bytes*, which is right for a dense model. MoE
    reads the same number of bytes but in 8 scattered regions per layer rather
    than one stream. If each region were small, that would cost real DRAM
    efficiency (row activates, no burst reuse).

    It is not small: one expert's FFN is `3 * d_model * expert_ffn` per layer,
    which at this shape is ~2.8 MB -- far above any DRAM page or burst. So the
    scatter costs address setup, not bandwidth. That is a genuinely good
    result for this design and worth recording, because the opposite (tiny
    expert slices) is common in models with many small experts.
    """
    llm = build_moe_llm()
    c = llm.cfg
    per_expert_per_layer = 3 * c.d_model * c.expert_ffn * weight_bits / 8.0
    per_expert_all_layers = per_expert_per_layer * c.n_layers
    active_expert_bytes = per_expert_all_layers * c.top_k
    return {
        "n_experts": c.n_experts,
        "top_k": c.top_k,
        "expert_ffn": c.expert_ffn,
        "d_model": c.d_model,
        "per_expert_per_layer_mb": per_expert_per_layer / 1e6,
        "per_expert_all_layers_gb": per_expert_all_layers / GB,
        "active_expert_gb": active_expert_bytes / GB,
        "regions_per_token": c.n_layers * c.top_k,
        # An expert slice is many times a DRAM page: the scatter costs
        # address setup, not burst efficiency.
        "times_a_dram_page": per_expert_per_layer / block_bytes,
        "scatter_is_free": per_expert_per_layer > 64 * block_bytes,
    }


def main() -> int:
    print("=" * 78)
    print(f"Device DRAM: {DECIDED_GB:.0f} GB (provisional)")
    print("=" * 78)

    print("\n-- 1. why 128 GB is a clean stopping point --")
    cap = CURRENT_CHANNELS * CAPACITY_PER_CHANNEL_GB
    bw = CURRENT_CHANNELS * LPDDR_CHANNEL_GBPS
    print(f"\n  {CURRENT_CHANNELS} channels x {CAPACITY_PER_CHANNEL_GB:.0f} GB = "
          f"{cap:.0f} GB capacity")
    print(f"  {CURRENT_CHANNELS} channels x {LPDDR_CHANNEL_GBPS:.1f} GB/s = "
          f"{bw:.0f} GB/s raw")
    print(f"\n  The 256-bit interface can move {bw:.0f} GB/s at 8.533 GT/s; the")
    print(f"  model plans on a round 256 GB/s, about 6% below capability, so")
    print(f"  the decode rates below are mildly pessimistic -- which is the")
    print(f"  safe direction for a decision.")
    print(f"\n  128 GB is the largest capacity the CURRENT pin count can hold.")
    print(f"  The interface was sized for 256 GB/s, not for capacity, and")
    print(f"  capacity happens to fill it exactly. Going to 129 GB would force")
    print(f"  a 5th channel: +64 pins, +2.8 mm^2 of PHY. So this decision costs")
    print(f"  nothing and the next one costs something.")

    print("\n-- 2. what model size fits --")
    print(f"\n  {'precision':>10} {'max params':>12}")
    for bits in (4, 6, 8):
        print(f"  {bits:>9}bit {DECIDED_GB * 8 / bits:>9.0f} B")
    llm = build_moe_llm()
    print(f"\n  this design at {llm.total_params() / GB:.1f} B fits at any of them.")

    print("\n-- 3. but capacity is not what limits bigger models --")
    print("\n  Decode reads the ACTIVE parameter set once per token, so")
    print("  tokens/s = bandwidth / active bytes per token. Capacity decides")
    print("  whether it fits; bandwidth decides whether it runs.\n")
    print(f"  {'model':<24} {'total':>7} {'active':>7} {'fits 128':>9} "
          f"{'tok/s':>7}  usable?")
    for r in larger_model_table():
        print(f"  {r['name']:<24} {r['total_b']:>6.0f}B {r['active_b']:>6.1f}B "
              f"{'yes' if r['fits'] else 'NO':>9} {r['tok_per_s']:>7.1f}  "
              f"{r['usable']}")
    print("\n  Read the dense rows: 128B dense fits 128 GB and runs at 4 tok/s.")
    print("  The capacity is there; the bandwidth is not. No amount of DRAM")
    print("  capacity fixes that -- only MoE (fewer active params) or more")
    print("  bandwidth (more channels, more pins) does.")

    print("\n-- 4. MoE is the only way to use 128 GB well --")
    print("\n  Total parameters grow while active parameters stay ~flat, so the")
    print("  decode rate holds while the model gets bigger. 128B MoE and 256B")
    print("  MoE with 20B active run at the same 25.6 tok/s; the difference is")
    print("  only whether the weights fit. That is exactly what the extra")
    print("  capacity buys, and it is why the capacity plan and the MoE story")
    print("  are the same plan.")

    print("\n-- 5. what 128 GB does for context --")
    print(f"\n  {'ctx':>9} {'KV GB':>8} {'total GB':>9} {'fits':>5} {'tok/s':>7}")
    for r in context_ceiling():
        tps = f"{r['tok_per_s']:>7.1f}" if r["fits"] else "     --"
        print(f"  {r['ctx']:>9} {r['kv_gb']:>8.2f} {r['total_gb']:>9.1f} "
              f"{'yes' if r['fits'] else 'NO':>5} {tps}")
    print("\n  (tok/s shown only where the working set fits; a rate for a")
    print("   configuration that cannot be resident would be misleading.)")
    print("\n  The tok/s column is the cost people forget: attention reads the")
    print("  whole KV cache every token, so long context slows every model as")
    print("  it fills. By 128k it is already 15 tok/s, and 1M does not fit at")
    print("  all -- 103 GB of KV plus 38 GB of weights is 141 GB.")
    print("  Capacity makes long context possible; it does not make it fast.")

    print("\n-- 6. does expert scatter cost bandwidth? --")
    ep = expert_access_pattern()
    print(f"\n  {ep['n_experts']} experts, top-{ep['top_k']}, "
          f"ffn={ep['expert_ffn']}")
    print(f"  one expert, one layer      {ep['per_expert_per_layer_mb']:>7.2f} MB")
    print(f"  one expert, all layers     {ep['per_expert_all_layers_gb']:>7.3f} GB")
    print(f"  active expert bytes/token  {ep['active_expert_gb']:>7.2f} GB")
    print(f"  scattered regions/token    {ep['regions_per_token']:>7d}")
    print(f"\n  A token opens {ep['regions_per_token']} separate DRAM regions "
          f"rather than")
    print(f"  streaming one range. That would matter if each region were small;")
    print(f"  each is {ep['times_a_dram_page']:.0f}x a DRAM page, so the scatter "
          f"costs address")
    print(f"  setup and not burst efficiency. A good result for this shape --")
    print(f"  it fails the other way in models with many tiny experts.")

    print("\n-- 7. open items for 'larger models' --")
    print("\n  1. BANDWIDTH, not capacity, is the binding constraint past ~128B")
    print("     dense. Going beyond 256 GB/s means either more channels (pins,")
    print("     PHY area) or a different memory type (HBM: interposer).")
    print("  2. MoE support is a SCHEDULER problem, not a capacity problem.")
    print("     The expert gather pattern decides whether the extra capacity is")
    print("     usable; that is the scheduler model this project does not have.")
    print("  3. KV at long context competes with weights for the same 128 GB.")
    print("     The budget is shared and must be planned together, not sized")
    print("     independently.")
    print("\n  Revisit when the larger-model target is named. 128 GB buys room")
    print("  for MoE and for context; it does not buy speed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
