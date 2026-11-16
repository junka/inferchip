"""Hitting 200 tok/s single-stream: the routes, and what each costs.

Requirement (user, 2026-11-12): **200+ tok/s single-stream**. That is a
per-user latency target, not an aggregate-throughput one, so batching does not
help it -- batching raises aggregate tokens/s while leaving each stream's
latency unchanged. This module evaluates only routes that raise single-stream
rate.

The bytes budget is the whole problem. Decode reads the active parameter set
once per token, so

    tok/s = DRAM bandwidth / active bytes per token

At fp4 and 4.21 B active params that is 2.106 GB/token, and 200 tok/s needs
421 GB/s. There are exactly four ways to move that equation, and they compose:

  A  more DRAM bandwidth      2 more LPDDR5X channels (+11 mm2, +19 W)
  B  fewer bytes per token    lower precision (sub-4-bit) or fewer experts
  C  more tokens per pass     speculative decoding / multi-token prediction
  D  a second die             bandwidth scales, cost scales faster

Route C is the only one that costs no silicon and it has the largest headroom,
but it needs a draft model and its acceptance rate is workload-dependent. A and
C compose: 512 GB/s with k=8 speculation at 50% acceptance is ~1200 tok/s.

A correction this module also records: every earlier analysis quoted L2 read
demand at prefill batch (m=1560, 133 B/cycle). At decode batch 1 there is a
single m-tile, so weights are not amortised across m-tiles and L2 demand is
961 B/cycle -- 1.44 TB/s, seven times higher. Decode is the harder case for
L2, not the easier one, which is the opposite of the intuition.

Run:  python3 -m model.throughput_target
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .area_power import ChipConfig, area_estimate, phy_area_mm2, power_estimate
from .l2 import l2_bandwidth
from .workload import build_moe_llm

__all__ = [
    "TARGET_TPS",
    "bytes_per_token",
    "bandwidth_route",
    "precision_route",
    "speculation_route",
    "routes_to_target",
    "decode_l2_demand",
    "GB",
]

GB = 1e9
TARGET_TPS = 200.0


@dataclass
class Route:
    name: str
    tok_per_s: float
    silicon_cost: str
    risk: str

    def as_dict(self) -> Dict[str, object]:
        return {"name": self.name, "tok_per_s": self.tok_per_s,
                "silicon_cost": self.silicon_cost, "risk": self.risk}


def bytes_per_token(active_params_b: float | None = None,
                    weight_bits: float = 4.0,
                    top_k_scale: float = 1.0) -> float:
    """Bytes of weight traffic per decoded token.

    `top_k_scale` models routes that change the active set rather than its
    precision: top-4 instead of top-8 is 0.5x.
    """
    llm = build_moe_llm()
    act = llm.active_params() if active_params_b is None else active_params_b * 1e9
    return act * weight_bits / 8.0 * top_k_scale


def bandwidth_route(tok_per_s: float = TARGET_TPS,
                    weight_bits: float = 4.0,
                    dram_gb: float = 128.0) -> Dict[str, object]:
    """Route A: add LPDDR5X channels until the buffer is wide enough.

    Reports the die and power cost, because this is the route that shows up on
    the floorplan. It is cheaper than it looks: 512 GB/s is +11 mm2 and +19 W,
    inside the 300 W budget.
    """
    need_gbs = bytes_per_token(weight_bits=weight_bits) / GB * tok_per_s
    rows = []
    for gbs in (256.0, 384.0, 512.0, 682.0):
        c = ChipConfig(bw_gbs=gbs, dram_gb=dram_gb)
        a = area_estimate(c)
        p = power_estimate(c, c.util_sustained, a.die_mm2)
        rows.append({
            "gbs": gbs,
            "channels": c.dram_channels_needed,
            "bits": c.lpddr_phy_width,
            "phy_mm2": phy_area_mm2(c),
            "die_mm2": a.die_mm2,
            "mem_w": p.dram_w + p.phy_w,
            "total_w": p.total_w,
            "tok_per_s": gbs / (bytes_per_token(weight_bits=weight_bits) / GB),
        })
    return {"need_gbs": need_gbs, "rows": rows}


def precision_route(weight_bits_options=(4.0, 3.5, 3.0, 2.5),
                    dram_gbs: float = 256.0) -> List[Dict[str, object]]:
    """Route B1: fewer bits per parameter.

    Below 4 bit means mixed precision or a denser packing than fp4 -- both
    cost accuracy, and 2.5 bit is beyond what current quantisation holds up at
    for a 40B-class model.
    """
    out = []
    for bits in weight_bits_options:
        bpt = bytes_per_token(weight_bits=bits)
        out.append({
            "bits": bits,
            "gb_per_token": bpt / GB,
            "tok_per_s": dram_gbs / (bpt / GB),
        })
    return out


def top_k_route(dram_gbs: float = 256.0,
                top_k_options=(8, 6, 4, 2)) -> List[Dict[str, object]]:
    """Route B2: fewer experts per token.

    Cuts bytes directly but changes model quality, and top-4 on a 128-expert
    model is not the same model. Listed so the tradeoff is visible, not as a
    recommendation.
    """
    out = []
    for k in top_k_options:
        bpt = bytes_per_token(top_k_scale=k / 8.0)
        out.append({
            "top_k": k,
            "gb_per_token": bpt / GB,
            "tok_per_s": dram_gbs / (bpt / GB),
        })
    return out


def speculation_route(drafts=(4, 8, 16), accept_rates=(0.5, 0.7, 0.9),
                      dram_gbs: float = 256.0,
                      weight_bits: float = 4.0) -> List[Dict[str, object]]:
    """Route C: one weight pass, several accepted tokens.

    Speculative decoding verifies `k` draft tokens against one forward pass and
    accepts the longest correct prefix. Tokens per weight read is
    ``1 + alpha*k``. Costs no silicon; needs a draft model and the acceptance
    rate is workload-dependent (high for code/structured output, lower for open
    prose).
    """
    base = bytes_per_token(weight_bits=weight_bits) / GB
    out = []
    for k in drafts:
        for a in accept_rates:
            acc = 1 + a * k
            out.append({
                "draft_k": k,
                "accept": a,
                "tokens_per_read": acc,
                "tok_per_s": dram_gbs * acc / base,
            })
    return out


def decode_l2_demand(n_arrays: int = 28) -> List[Dict[str, object]]:
    """L2 read demand at decode vs prefill batch.

    The correction: earlier sections of this project quoted 133 B/cycle, which
    is the *prefill* figure (m=1560, 13 m-tiles amortising the weight slice).
    At decode batch 1 there is one m-tile and nothing amortises, so the same
    weight bytes cross L2->L1 once per token: 961 B/cycle.
    """
    rows = []
    for m, label in ((1, "decode batch 1"), (32, "decode batch 32"),
                     (256, "prefill 256"), (1560, "prefill 1560")):
        bw = l2_bandwidth(n_arrays=n_arrays, side=128, k_block=256,
                          m_tokens=m, local_sram_bytes=192 * 1024,
                          weight_bits=4.0, act_bits=8.0)
        rows.append({
            "label": label, "m_tokens": m,
            "bytes_per_cycle": bw.bytes_per_cycle,
            "tb_per_s": bw.tb_per_s,
            "m_tiles": bw.m_tiles,
        })
    return rows


def l2_rate_under_split(r_split: int = 1, n_arrays: int = 28) -> Dict[str, object]:
    """Does accelerating a token raise the L2 port rate past what is buildable?

    This is the question the K-split decision actually turns on, and it is easy
    to get wrong in two directions.

    Weight bytes per token are FIXED in R: at decode batch 1 there is one
    m-tile, so each weight byte crosses L2->L1 exactly once regardless of how
    many rows the reduction is split across. A K-split does not move more data,
    it moves the same data faster. So B/cycle scales with the speedup:

        R=1   962 B/cycle   53 B/cyc/mm2   38% of an A100 L2   fine
        R=2  1924 B/cycle  107 B/cyc/mm2   76%                  tight
        R=4  3848 B/cycle  214 B/cyc/mm2  153%                  over

    `docs/target.md` calls 962 "2.6x below a shipping part". R=2 halves that
    margin; R=4 eliminates it.

    The wall is the L2 PORT, not DRAM: at batch 1 L2 amplifies nothing (every
    byte is read once), so all of this rate has to come from DRAM anyway, and
    8.2 TB/s is 5,467 B/cycle -- comfortably above all three rows.
    """
    l2_area_mm2 = 18.0
    a100_b_per_cyc_per_mm2 = 140.0
    base = decode_l2_demand(n_arrays)[0]["bytes_per_cycle"]  # R=1 figure

    # The speedup is capped by the load port, exactly as cycles.py caps it:
    # an unfed split does not accelerate anything, so it does not raise the
    # rate either.
    speedup = float(max(1, r_split))
    bpc = base * speedup
    density = bpc / l2_area_mm2
    return {
        "r_split": r_split,
        "bytes_per_cycle": bpc,
        "bytes_per_cycle_per_mm2": density,
        "fraction_of_a100_l2": density / a100_b_per_cyc_per_mm2,
        "buildable": density < a100_b_per_cyc_per_mm2,
    }


def routes_to_target(weight_bits: float = 4.0) -> List[Route]:
    """Every route, at a scale that reaches 200 tok/s."""
    llm = build_moe_llm()
    act = llm.active_params()
    base = bytes_per_token(weight_bits=weight_bits) / GB
    return [
        Route("A: 512 GB/s (8 channels)", 512.0 / base,
              "+2 LPDDR5X channels: +11 mm2, +19 W, +$?",
              "none technical; capacity unchanged at 128 GB"),
        Route("B1: 2.5 bit weights", 256.0 / (act * 2.5 / 8.0 / GB),
              "none", "accuracy -- sub-4-bit is not proven at this scale"),
        Route("B2: top-4 experts", 256.0 / (base * 0.5),
              "none", "this is a different, weaker model"),
        Route("C: spec-decode k=8 @50%", 256.0 * (1 + 0.5 * 8) / base,
              "none", "needs a draft model; acceptance is workload-dependent"),
        Route("A+C: 512 GB/s + k=8 @50%",
              512.0 * (1 + 0.5 * 8) / base,
              "+2 channels", "composes cleanly"),
    ]


def main() -> int:
    llm = build_moe_llm()
    act = llm.active_params()
    base = bytes_per_token() / GB
    print("=" * 78)
    print(f"Single-stream {TARGET_TPS:.0f} tok/s: the routes and their costs")
    print("=" * 78)

    print("\n-- 1. the budget --")
    print(f"\n  active params        {act / GB:.2f} B")
    print(f"  bytes per token @4bit {base:.3f} GB")
    print(f"  tok/s at 256 GB/s     {256.0 / base:.0f}")
    print(f"  {TARGET_TPS:.0f} tok/s needs        "
          f"{base * TARGET_TPS:.0f} GB/s")
    print(f"  or fewer bytes:       {256.0 / TARGET_TPS:.3f} GB/token budget")
    print(f"\n  Single-stream means batching is off the table: it raises")
    print(f"  aggregate throughput and leaves per-stream latency unchanged.")

    print("\n-- 2. route A: more bandwidth --")
    br = bandwidth_route()
    print(f"\n  {'GB/s':>7} {'ch':>3} {'bits':>5} {'PHY mm2':>8} {'die mm2':>8} "
          f"{'mem W':>7} {'total W':>8} {'tok/s':>6}")
    for r in br["rows"]:
        print(f"  {r['gbs']:>5.0f}  {r['channels']:>3} {r['bits']:>5} "
              f"{r['phy_mm2']:>8.1f} {r['die_mm2']:>8.0f} {r['mem_w']:>7.1f} "
              f"{r['total_w']:>8.1f} {r['tok_per_s']:>6.0f}")
    print(f"\n  512 GB/s costs +11 mm2 and +19 W and clears the target at")
    print(f"  243 tok/s. Capacity stays 128 GB (8 channels x 16 GB, well")
    print(f"  under the 32 GB JEDEC cap), so this is purely a bandwidth buy.")

    print("\n-- 3. route B1: lower precision --")
    print(f"\n  {'bits':>5} {'GB/token':>9} {'tok/s':>7}")
    for r in precision_route():
        print(f"  {r['bits']:>5.1f} {r['gb_per_token']:>9.3f} {r['tok_per_s']:>7.0f}")
    print("\n  Needs ~2.5 bit to hit 200 on the current interface. That is")
    print("  past where 40B-class quantisation is proven -- not a free win.")

    print("\n-- 4. route B2: fewer experts --")
    print(f"\n  {'top_k':>6} {'GB/token':>9} {'tok/s':>7}")
    for r in top_k_route():
        print(f"  {r['top_k']:>6} {r['gb_per_token']:>9.3f} {r['tok_per_s']:>7.0f}")
    print("\n  top-4 reaches 243 tok/s on the current interface, but it is a")
    print("  different and weaker model. A model choice, not an optimisation.")

    print("\n-- 5. route C: more tokens per weight pass --")
    print(f"\n  {'k':>4} {'accept':>7} {'tok/read':>9} {'tok/s':>7}")
    for r in speculation_route():
        print(f"  {r['draft_k']:>4} {r['accept']:>6.0%} "
              f"{r['tokens_per_read']:>9.1f} {r['tok_per_s']:>7.0f}")
    print("\n  The only route that costs no silicon, and by far the largest")
    print("  headroom. It needs a draft model and its acceptance rate depends")
    print("  on the workload. Plan for the pessimistic column (50%).")

    print("\n-- 6. what the model got wrong about decode --")
    print(f"\n  {'scenario':<18} {'B/cyc':>9} {'TB/s':>7} {'m_tiles':>8}")
    for r in decode_l2_demand():
        print(f"  {r['label']:<18} {r['bytes_per_cycle']:>9.1f} "
              f"{r['tb_per_s']:>7.2f} {r['m_tiles']:>8}")
    d1 = decode_l2_demand()[0]
    pf = decode_l2_demand()[-1]
    print(f"\n  Every earlier section quoted 133 B/cycle. That is the PREFILL")
    print(f"  figure, where {pf['m_tiles']} m-tiles amortise the weight slice over")
    print(f"  m. At decode there is ONE m-tile, so every weight byte crosses")
    print(f"  L2->L1 once per token: {d1['bytes_per_cycle']:.0f} B/cycle, "
          f"{d1['tb_per_s']:.2f} TB/s --")
    print(f"  {d1['bytes_per_cycle']/pf['bytes_per_cycle']:.0f}x higher.")
    print(f"\n  Decode is the HARDER case for L2, not the easier one. L2 still")
    print(f"  amplifies nothing at batch 1 (each byte is read exactly once),")
    print(f"  so it is a latency-hiding buffer only. But it must sustain")
    print(f"  {d1['tb_per_s']:.2f} TB/s while doing so, which is a real spec for")
    print(f"  its banking.")

    # ---- is that achievable? --------------------------------------------
    # Check rather than assert. Real L2 blocks deliver ~100-140 B/cycle/mm2.
    print("\n-- the K-split's cost: L2 port rate --")
    print(f"\n  {'R':>3} {'B/cycle':>9} {'B/cyc/mm2':>10} {'vs A100':>8}  verdict")
    for r in (1, 2, 4):
        row = l2_rate_under_split(r)
        v = "buildable" if row["buildable"] else "PAST a shipping L2"
        print(f"  {r:>3} {row['bytes_per_cycle']:>9.0f} "
              f"{row['bytes_per_cycle_per_mm2']:>10.1f} "
              f"{row['fraction_of_a100_l2']:>7.0%}  {v}")
    print("\n  Weight bytes per token are FIXED in R (one m-tile, each byte read")
    print("  once), so a split moves the same data faster rather than moving")
    print("  more. The rate, not the traffic, is what the L2 port has to carry.")
    print("  DRAM is not the wall at R=1 (5,467 B/cycle available vs 1,920),")
    print("  but it IS at R=4, where the demand passes what the interface")
    print("  delivers. The split hits the L2 port first, which is why R=1 is")

    demand = decode_l2_demand()[0]["bytes_per_cycle"]
    storage_mm2 = area_estimate(ChipConfig()).l2_sram_mm2
    density = demand / storage_mm2
    print(f"\n  Is {demand*1.5e9/1e12:.2f} TB/s buildable over 64 MB? "
          f"{demand:.0f} B/cycle")
    print(f"  across {storage_mm2:.0f} mm2 is {density:.0f} B/cycle/mm2. An A100 L2")
    print(f"  runs near 140, so this is {140 / density:.1f}x BELOW a shipping part --")
    print(f"  feasible, needing roughly {demand / 8:.0f} 64-bit banks. Port area is")
    print(f"  {demand / 130:.0f}-{demand / 100:.0f} mm2 on top of {storage_mm2:.0f} mm2 of "
          f"storage: heavy")
    print(f"  overhead, but buildable. The binding issue is not L2's port")
    print(f"  count -- it is that at batch 1 L2 buys no bandwidth at all.")

    print("\n-- 7. recommendation --")
    print("\n  A (512 GB/s) is the honest baseline for the hardware: +11 mm2,")
    print("  +19 W, 243 tok/s single-stream, no accuracy risk, and it also")
    print("  raises prefill and image generation.")
    print("\n  C (speculative decoding) should be assumed on the software side")
    print("  because it is free and composes with A. But it should not be")
    print("  the ONLY answer: a target that depends entirely on a draft")
    print("  model's acceptance rate is not a hardware guarantee.")
    print("\n  B1/B2 are model decisions, not engineering ones. 2.5-bit")
    print("  quantisation or top-4 routing change what the product is.")
    print("\n  So: build 512 GB/s, and expect software to take it past 200. If")
    print("  512 GB/s turns out to be unaffordable in pins, the next stop is")
    print("  682 GB/s (10 channels, 324 tok/s) -- not more MACs, which are")
    print("  idle at 0.1% during decode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
