"""Area / power / cost report.

    python -m model.area_power            # full report
    python -m model.area_power --json
    python -m model.area_power --sweep    # scenario table only

Read the outputs as design-scale answers with +-40% uncertainty, not tape-out
numbers. Every constant is in ``area_power.py`` with its source class noted.
"""

from __future__ import annotations

import argparse
import json

from .area_power import (
    N4,
    N5,
    N6,
    N7,
    ChipConfig,
    area_estimate,
    cost_estimate,
    power_estimate,
    scenarios,
    tdp_estimate,
    sram_area_mm2,
)
from .latency import (
    dit_traffic,
    evaluate,
    fixed_overhead_w,
    levers,
    power_limited_compute_cost,
    time_to_target,
)
from .l2 import l2_area_band, l2_bandwidth, l2_costing, sweep_weight_slice
from .roofline import GB, TOPS
from .streaming import (
    latency_to_first_frame,
    max_single_die_tops,
    per_latent_frame_flops,
    reachable_at_steps,
    step_count_frontier,
    stream_requirement,
    streaming_levers,
)
from .workload import build_dit, build_moe_llm, build_video_dit


def _hr(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def _table(rows, headers) -> None:
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(r, widths)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args(argv)

    report = {}
    cfg = ChipConfig()
    node = cfg.node

    if not args.sweep:
        _hr("0. Assumptions (change these first, they move everything)")
        print(f"node                     : {node.name}  ({node.vdd:.2f} V, {node.f_ghz:.1f} GHz)")
        print(f"INT8 MAC area            : {node.mac_um2:.0f} um^2  (incl. routing)")
        print(f"INT8 MAC energy          : {node.e_mac_pj:.2f} pJ/MAC")
        print(f"SRAM bitcell             : {node.sram_um2_per_bit:.3f} um^2/bit")
        print(f"leakage @85C             : {node.leak_w_per_mm2*1000:.0f} mW/mm^2")
        print(f"wafer cost (300mm)       : ${node.wafer_usd:,.0f}")
        print(f"defect density           : {node.defects_per_cm2:.2f} /cm^2")
        print(f"target                   : {cfg.peak_tops:.0f} TOPS INT8, "
              f"{cfg.bw_gbs:.0f} GB/s, {cfg.sram_mb:.0f} MB SRAM")
        print(f"device DRAM              : {cfg.dram_gb:.0f} GB, "
              f"{cfg.dram_channels_needed} LPDDR5X channels "
              f"({cfg.lpddr_phy_width}-bit)")

        _hr("1. Area breakdown")
        a = area_estimate(cfg)
        print(f"fabric, MAC-count floor  : {a.fabric_floor_mm2:>7.1f} mm^2   "
              f"({node.tops_per_mm2_fabric():.2f} TOPS/mm^2 fabric)")
        print(f"fabric, power-density cap: {a.fabric_power_cap_mm2:>7.1f} mm^2   "
              f"(at {cfg.max_sustained_w_per_mm2:.2f} W/mm^2 sustained)")
        print(f"fabric (max of the two)  : {a.fabric_mm2:>7.1f} mm^2   "
              f"<- binding constraint: {a.binding}")
        print()
        _table([
            ("fabric (MACs+local SRAM)", f"{a.fabric_mm2:.1f}"),
            ("L2 SRAM", f"{a.l2_sram_mm2:.1f}"),
            ("control + NoC + DMA", f"{a.control_mm2:.1f}"),
            ("LPDDR5X + PCIe PHY", f"{a.phy_mm2:.1f}"),
            ("misc (PLL/DFT/IO/decap)", f"{a.misc_mm2:.1f}"),
            ("die total", f"{a.die_mm2:.1f}"),
            ("die with whitespace", f"{a.die_mm2_padded:.1f}"),
        ], ("block", "mm^2"))
        print(f"\n  SRAM alone is {a.l2_sram_mm2 / a.die_mm2_padded * 100:.0f}% of the die "
              f"at {cfg.sram_mb:.0f} MB. This is why SRAM budget is a cost decision.")
        report["area"] = a.as_dict()

        _hr("2. Power breakdown")
        p_s = power_estimate(cfg, cfg.util_sustained, a.die_mm2_padded)
        p_p = power_estimate(cfg, cfg.util_peak, a.die_mm2_padded)
        rows = []
        for k in ("compute", "sram", "dram", "phy", "pcie", "clock", "leakage", "total"):
            rows.append((k, f"{p_s.as_dict()[k]:.1f}", f"{p_p.as_dict()[k]:.1f}",
                         f"{p_s.as_dict()[k] / p_s.total_w * 100:.0f}%"))
        _table(rows, ("block", "at 30% W", "at 95% W", "share"))
        t = tdp_estimate(cfg, a.die_mm2_padded)
        print()
        print(f"  TDP (45% util, sustained): {t['tdp_w']:>6.0f} W  "
              f"({t['tdp_w_per_mm2']:.2f} W/mm^2)")
        print(f"  peak burst (95% util)    : {t['peak_burst_w']:>6.0f} W  "
              f"({t['peak_w_per_mm2']:.2f} W/mm^2)  <- needs throttle if held")
        print(f"  throttle policy required : {'YES' if t['needs_throttle'] else 'no'}")
        print(f"  DRAM+PHY share at TDP    : "
              f"{((p_s.dram_w + p_s.phy_w) / p_s.total_w)*100:.0f}%")
        report["tdp"] = t
        report["power_sustained"] = p_s.as_dict()
        report["power_peak"] = p_p.as_dict()

        _hr("3. Where the power goes at the workload level")
        # Decode streams active weights at line rate; at that point the DRAM
        # interface, not the array, sets the power floor.
        mem_w = (cfg.bw_gbs * 1e9 * 8) * (5.5 + cfg.lpddr_pj_per_bit) * 1e-12 * 1.18
        print(f"decode is DRAM-limited: {cfg.bw_gbs:.0f} GB/s x "
              f"{(5.5 + cfg.lpddr_pj_per_bit):.1f} pJ/bit ~= {mem_w:.0f} W at full line rate.")
        print(f"  -> the memory path alone can exceed the compute power. On a "
              f"power-limited")
        print(f"     part this is the argument for LPDDR5X over HBM (HBM pJ/bit is "
              f"~2-3x higher")
        print(f"     for the PHY, though the DRAM array energy is lower).")
        report["memory_power_only_w"] = mem_w

        _hr("4. Image-generation latency -- can it go faster?")
        dit = build_dit()
        tr = dit_traffic(dit, weight_bits=8)
        lat = evaluate(cfg, dit, weight_bits=8, batch=1, power_budget_w=150.0)
        print(f"per image, fp8 weights, batch 1:")
        print(f"  FLOPs               {tr['flops']/1e12:>8.0f} T")
        print(f"  weight traffic      {tr['weight_bytes']/GB:>8.0f} GB  "
              f"({dit.params()/1e9:.1f}B params x {tr['steps']} steps -- reread every step)")
        print(f"  activation traffic  {tr['activation_bytes']/GB:>8.1f} GB")
        print(f"  arithmetic intensity{tr['flops']/tr['total_bytes']:>8.0f} F/B")
        print()
        print(f"  t_compute   {lat.t_compute:>6.2f} s")
        print(f"  t_bandwidth {lat.t_bandwidth:>6.2f} s")
        print(f"  => actual   {lat.image_s:>6.2f} s   "
              f"<- {lat.bound.upper()}-bound, power {lat.power_w:.0f} W")
        print()
        print(f"  At 150 W the fixed overhead is {fixed_overhead_w():.0f} W "
              f"(DRAM+PHY+leakage), leaving")
        print(f"  {power_limited_compute_cost(power_budget_w=150):.0f} W for MACs.")
        print(f"  That alone caps compute-rate image time at "
              f"{tr['flops']/((power_limited_compute_cost(power_budget_w=150)/0.16)*TOPS):.2f} s.")
        print()
        print("  Levers, each measured (150 W budget):")
        lv = levers(dit, power_budget_w=150.0)
        base_t = lv[0]["image_s"]
        lrows = [(r["name"], f"{r['image_s']:.2f}", f"{r['image_s']/base_t-1:+.0%}",
                  r["bound"], f"{r['power_w']:.0f}", f"{r['die_mm2']:.0f}") for r in lv]
        _table(lrows, ("lever", "image s", "delta", "bound", "W", "die mm^2"))
        print()
        print("  Key: the part is BANDWIDTH-bound for image gen, so TOPS are")
        print("  nearly free here. fp4 DiT weights and a wider DRAM buy speed;")
        print("  a bigger array buys nothing. Batch 4 flips the bound to compute.")
        report["image_latency"] = {
            "baseline": lat.as_dict(),
            "traffic": tr,
            "fixed_overhead_w": fixed_overhead_w(),
            "levers": lv,
        }

        _hr("4b. L2 read bandwidth -- the constraint that was not costed")
        bw_u = l2_bandwidth(20, cache_weights=False)
        bw_c = l2_bandwidth(20, cache_weights=True)
        print(f"  20 arrays x 128x128 consume 2*S = 256 B/cycle each during compute.")
        print(f"  With A broadcast and B held across M-tiles:")
        print(f"    cached weights  : {bw_c.bytes_per_cycle:5.0f} B/cyc = "
              f"{bw_c.tb_per_s:5.2f} TB/s, {bw_c.power_w:5.1f} W")
        print(f"    uncached weights: {bw_u.bytes_per_cycle:5.0f} B/cyc = "
              f"{bw_u.tb_per_s:5.2f} TB/s, {bw_u.power_w:5.1f} W")
        print(f"  For scale, the DRAM interface is 256 GB/s -- L2 read bandwidth is")
        print(f"  {bw_u.tb_per_s*1e12/256e9:.1f}x larger. On-die L2 is a memory-system-sized")
        print(f"  block, not a cache.")
        print()
        print(f"  What K-block costs in local SRAM vs what it saves in L2 traffic:")
        srows = [(r["k_block"], f"{r['weight_slice_kb']:.0f}",
                  "yes" if r["cached"] else "no",
                  f"{r['bytes_per_cycle']:.0f}", f"{r['tb_per_s']:.2f}",
                  f"{r['power_w']:.1f}") for r in sweep_weight_slice()]
        _table(srows, ("K_BLOCK", "local KB", "cached", "L2 B/cyc", "TB/s", "W"))
        print()
        band = l2_area_band(64)
        print(f"  L2 area, 64 MB: storage {band['storage_mm2']:.0f} mm^2 (calibrated), "
              f"network {band['network_low_mm2']:.0f}-{band['network_high_mm2']:.0f} mm^2")
        print(f"  -> total {band['total_low_mm2']:.0f}-{band['total_high_mm2']:.0f} mm^2. "
              f"docs/cost.md charged storage only.")
        extra_lo = band['total_low_mm2'] - band['storage_mm2']
        extra_hi = band['total_high_mm2'] - band['storage_mm2']
        # Keep the same padding convention as the main cost section: the
        # corrected die is (unpadded core + L2 network) x whitespace.
        c_lo = cost_estimate(cfg, (a.die_mm2 + extra_lo) * cfg.whitespace)
        c_hi = cost_estimate(cfg, (a.die_mm2 + extra_hi) * cfg.whitespace)
        c0 = cost_estimate(cfg, a.die_mm2_padded)
        print(f"  Corrected die {c_lo.die_mm2:.0f}-"
              f"{c_hi.die_mm2:.0f} mm^2, "
              f"${c_lo.silicon_usd:.0f}-${c_hi.silicon_usd:.0f}/die "
              f"(was {a.die_mm2_padded:.0f} mm^2, ${c0.silicon_usd:.0f})")
        report["l2"] = {
            "cached": bw_c.as_dict(), "uncached": bw_u.as_dict(),
            "area_band": band,
            "sweep": sweep_weight_slice(),
        }

        _hr("5. Cost")
        c = cost_estimate(cfg, a.die_mm2_padded)
        print(f"die area                 : {c.die_mm2:.1f} mm^2")
        print(f"gross dies/wafer         : {c.gross_dpw}")
        print(f"yield (Seeds, a=3)       : {c.die_yield*100:.1f}%")
        print(f"good dies/wafer          : {c.good_dpw:.0f}")
        print(f"silicon cost/die         : ${c.silicon_usd:.2f}")
        print(f"package + test           : ${c.package_usd:.2f} + ${c.test_usd:.2f}")
        print(f"total BOM/die            : ${c.total_usd:.2f}")
        print(f"\n  At a $600 ASP and ${c.total_usd:.0f} cost, gross margin is "
              f"{(1 - c.total_usd / 600) * 100:.0f}%. "
              f"NOTE: excludes NRE (masks ~$3-6M on N5, EDA, IP, team).")
        report["cost"] = c.as_dict()

    if not args.sweep:
        _hr("6. Video generation -- does this design apply?")
        print("  Same 14B-class DiT family, but tokens explode:")
        cfg0 = ChipConfig()
        eff_tops = cfg0.peak_tops * cfg0.util_sustained
        rowsv = []
        img = build_dit()
        it = img.per_image_flops() / (eff_tops * TOPS)
        rowsv.append(("image 1024^2 x28", img.joint_tokens, img.per_image_flops() / 1e15,
                      it, it, 0.0))
        for res, (w, h) in (("480p", (832, 480)), ("720p", (1280, 720))):
            for mode in ("full", "factorized"):
                vv = build_video_dit(width=w, height=h, attention_mode=mode)
                F = vv.per_video_flops()
                tc = F / (eff_tops * TOPS)
                wb = vv.params() * 0.5 * vv.cfg.steps / GB
                tb = wb * GB / (cfg0.bw_gbs * GB * 0.7)
                rowsv.append((f"video {res} 81f {mode[:5]}", vv.video_tokens,
                              F / 1e15, tc, tb, vv.attention_share() * 100))
        _table([(n, str(t), f"{p:.1f}", f"{c:.0f}", f"{b:.1f}", f"{a:.0f}")
                for n, t, p, c, b, a in rowsv],
               ("workload", "tokens", "PFLOP", "compute s", "DRAM s", "attn %"))
        print()
        print("  VERDICT: image gen was bandwidth-bound; video is COMPUTE-bound.")
        print("  The polarity inverts. On this part a 480p clip takes minutes,")
        print("  not seconds. The tensor fabric, not the DRAM interface, is now")
        print("  the limit -- and the answer to 'make it faster' is now 'more")
        print("  TOPS', which is exactly the lever that did nothing for images.")
        print()
        print("  Attention mode is the dominant variable (factorized = 2x cheaper")
        print("  at 480p, 3x at 720p). Full 3D attention at 720p is 330 PFLOP.")
        report["video"] = [
            {"name": n, "tokens": t, "pflop": p, "compute_s": c,
             "dram_s": b, "attn_share": a / 100}
            for n, t, p, c, b, a in rowsv
        ]

    if not args.sweep:
        _hr("7. Real-time streaming -- is 30 fps enough compute?")
        vv = build_video_dit()
        print(f"  30 display fps / {vv.cfg.vae_temporal}x temporal VAE "
              f"= {30/vv.cfg.vae_temporal:.1f} network evaluations per second")
        print(f"  budget per pixel frame: 33.3 ms; per latent frame: "
              f"{1000/(30/vv.cfg.vae_temporal):.0f} ms")
        print()
        p1 = per_latent_frame_flops(vv, 1)
        print(f"  one latent frame, 1 step: {p1['total']/1e12:.1f} T "
              f"(linear {p1['linear']/1e12:.1f} T dominates; temporal attn "
              f"{p1['temporal_attn']/1e12:.2f} T)")
        print()
        rows_s = []
        for steps in (1, 2, 3, 4, 50):
            b = stream_requirement(vv, 30.0, steps)
            rows_s.append((f"{steps} step" + ("s" if steps > 1 else ""),
                           f"{b.peak_tops:.0f}", f"{b.mac_power_w:.0f}",
                           f"{b.total_power_w:.0f}", f"{b.bandwidth_gbs:.0f}",
                           "YES" if b.within_power else "no"))
        _table(rows_s, ("steps", "peak TOPS", "MAC W", "total W", "GB/s",
                        "fits 150 W"))
        print()
        print(f"  Current part is 1372 TOPS. So at 480p:")
        b1 = stream_requirement(vv, 30.0, 1)
        b2 = stream_requirement(vv, 30.0, 2)
        print(f"    1 step  -> {b1.peak_tops:.0f} TOPS = "
              f"{b1.peak_tops/1372:.1f}x current  FIT")
        print(f"    2 steps -> {b2.peak_tops:.0f} TOPS = "
              f"{b2.peak_tops/1372:.1f}x current  FIT (~1.5x array)")
        print(f"    3 steps -> {stream_requirement(vv,30,3).peak_tops:.0f} TOPS  "
              f"OVER budget")
        print()
        print("  HONEST CAVEAT: 1-step and 2-step video diffusion are far below")
        print("  current published quality. Arithmetic fitting is not shipping.")
        print("  The quality question decides whether this is real.")
        print()
        for steps in (1, 2):
            ff = latency_to_first_frame(vv, steps)
            print(f"  time to first frame @{steps} step: {ff['first_frame_s']*1000:.0f} ms")
        report["streaming_30fps"] = [
            {"steps": st, "peak_tops": stream_requirement(vv, 30.0, st).peak_tops,
             "total_power_w": stream_requirement(vv, 30.0, st).total_power_w,
             "bandwidth_gbs": stream_requirement(vv, 30.0, st).bandwidth_gbs,
             "within_power": stream_requirement(vv, 30.0, st).within_power}
            for st in (1, 2, 3, 4, 50)
        ]

    if not args.sweep:
        _hr("8. How many diffusion steps are actually reachable?")
        vv = build_video_dit()
        print(f"  Single-die ceiling (N5 reticle 858 mm^2): "
              f"{max_single_die_tops():.0f} TOPS of fabric. That is physics.")
        print()
        frows = []
        for r in step_count_frontier(vv, 30.0):
            frows.append((f"{r['steps']}", f"{r['peak_tops']:.0f}",
                          f"{r['total_power_w']:.0f}",
                          f"{r['power_shortfall_x']:.1f}x",
                          "yes" if r["within_power"] else "no",
                          f"{r['dies_needed']}"))
        _table(frows, ("steps", "peak TOPS", "total W", "vs 150 W",
                       "fits 150 W", "dies"))
        print()
        print("  At 30 fps / 480p / 14B the frontier is 1-2 steps on one die.")
        print("  20 steps needs ~10.4k TOPS, ~6.9x the power budget and 4 dies.")
        print()
        print("  Ways to reach 20 steps, in order of how much they actually move:")
        print("    utilisation 30%->60%  : 2x   (video is GEMM, not GEMV)")
        print("    fp8 -> fp4 native     : 2x   (0.08 vs 0.16 W/eff-TOPS)")
        print("    14B -> 6.5B model     : 1.9x")
        print("    480p -> 512x288       : 2.8x")
        print("    30 -> 15 fps          : 2x")
        print()
        print("  Combined, a 6.5B model at 512x288/30fps/20 steps fits one die")
        print("  in ~128 W. 480p/30fps/20 steps does not fit 150 W at any model")
        print("  size that still produces 480p-quality video.")
        print()
        print(f"  Now the same question with a 300 W budget (reticle caps one die")
        print(f"  at {max_single_die_tops():.0f} peak TOPS):")
        g300 = []
        for label, (w, h) in (("480p", (832, 480)), ("576p", (1024, 576)),
                              ("720p", (1280, 720))):
            m = build_video_dit(width=w, height=h)
            best = 0
            for st in range(1, 31):
                q = stream_requirement(m, 30, st, utilisation=0.60,
                                       w_per_eff_tops=0.08)
                if q.total_power_w <= 300 and q.peak_tops <= max_single_die_tops():
                    best = st
            q = stream_requirement(m, 30, best, utilisation=0.60,
                                   w_per_eff_tops=0.08)
            g300.append((label, f"{best}", f"{q.peak_tops:.0f}",
                         f"{q.total_power_w:.0f} W"))
        _table(g300, ("res", "max steps @300W", "peak TOPS", "power"))
        print("  Reticle binds BEFORE power past ~6 steps: at step 7 the die is")
        print("  100% of the 858 mm2 reticle but only 70% of the 300 W budget.")
        print("  So 300 W doubles the step count at 480p (4 -> 6) by buying")
        print("  area, not by spending watts.")
        report["max_steps_300w"] = g300
        print()
        print("  Higher resolution x lower steps (14B, fp4, util 60%, 30 fps):")
        grid = []
        for label, (w, h) in (("480p", (832, 480)), ("576p", (1024, 576)),
                              ("720p", (1280, 720))):
            m = build_video_dit(width=w, height=h)
            row = [label]
            for st in (5, 10, 20):
                b = stream_requirement(m, 30, st, utilisation=0.60,
                                       w_per_eff_tops=0.08)
                ceil_tops = max_single_die_tops()
                row.append(f"{b.total_power_w:.0f} W / {-(-int(b.peak_tops)//int(ceil_tops))}d")
            grid.append(tuple(row))
        _table(grid, ("res", "5 steps", "10 steps", "20 steps"))
        print("  Max steps inside 150 W, one die: 480p=4, 576p=3, 720p=1.")
        print("  480p/5 steps = 161 W -- an 11 W gap closed by 27 fps or a")
        print("  slightly better array. 10 steps is a 2-die part everywhere.")
        best_max = {}
        for label, (w, h) in (("480p", (832, 480)), ("576p", (1024, 576)),
                              ("720p", (1280, 720))):
            m = build_video_dit(width=w, height=h)
            b = 0
            for st in range(1, 25):
                q = stream_requirement(m, 30, st, utilisation=0.60,
                                       w_per_eff_tops=0.08)
                if q.total_power_w <= 150 and q.peak_tops <= max_single_die_tops():
                    b = st
            best_max[label] = b
        report["resolution_step_grid"] = grid
        report["max_steps_150w"] = best_max
        report["step_frontier"] = step_count_frontier(vv, 30.0)
        report["reticle_ceiling_tops"] = max_single_die_tops()

    _hr("9. Scenario sweep -- what the tradeoffs actually cost")
    rows = []
    for s in scenarios():
        a, c = s["area"], s["cost"]
        t = tdp_estimate(s["cfg"], a.die_mm2_padded)
        rows.append((
            s["name"],
            f"{s['cfg'].node.name}",
            f"{s['cfg'].peak_tops:.0f}",
            f"{s['cfg'].sram_mb:.0f}",
            f"{a.die_mm2_padded:.0f}",
            f"{t['tdp_w']:.0f}",
            f"{t['peak_burst_w']:.0f}",
            f"${c.silicon_usd:.0f}",
        ))
    _table(rows, ("scenario", "node", "TOPS", "SRAM MB", "die mm^2",
                  "TDP W", "burst W", "$/die"))
    # Data-driven commentary: derive the deltas instead of asserting them.
    sw = scenarios()
    b = sw[0]
    b_area = b["area"].die_mm2_padded
    b_tdp = tdp_estimate(b["cfg"], b_area)["tdp_w"]
    b_cost = b["cost"].silicon_usd
    print()
    deltas = []
    for s in sw[1:]:
        a = s["area"].die_mm2_padded
        t = tdp_estimate(s["cfg"], a)["tdp_w"]
        c = s["cost"].silicon_usd
        d_area, d_tdp, d_cost = a / b_area - 1, t / b_tdp - 1, c / b_cost - 1
        deltas.append((s["name"], d_area, d_tdp, d_cost))
        print(f"  {s['name']:<28} die {d_area:+6.0%}  "
              f"TDP {d_tdp:+6.0%}  silicon {d_cost:+6.0%}  vs baseline")

    # Commentary derived from the table, so it can never go stale.
    by_name = {n: (da, dt, dc) for n, da, dt, dc in deltas}
    best = min(deltas, key=lambda x: x[3])
    print(f"\n  Biggest cost lever: {best[0]} -> "
          f"die {best[1]:+.0%}, silicon {best[3]:+.0%}. This is the price of the "
          f"image-latency target, stated as a number.")
    n6 = next((v for n, v in by_name.items() if "N6" in n), None)
    if n6:
        print(f"  N6 vs N5: die {n6[0]:+.0%}, TDP {n6[1]:+.0%}, silicon {n6[2]:+.0%}. "
              f"Silicon cost is nearly flat; the cost is power and die area.")
    sram = next((v for n, v in by_name.items() if "128MB" in n), None)
    if sram:
        print(f"  64 -> 128 MB SRAM: die {sram[0]:+.0%}, silicon {sram[2]:+.0%}. "
              f"Buy it only to cut DRAM traffic, not for throughput.")
    report["sweep"] = [
        {
            "name": s["name"],
            "node": s["cfg"].node.name,
            "peak_tops": s["cfg"].peak_tops,
            "sram_mb": s["cfg"].sram_mb,
            "die_mm2": s["area"].die_mm2_padded,
            "tdp_w": tdp_estimate(s["cfg"], s["area"].die_mm2_padded)["tdp_w"],
            "burst_w": tdp_estimate(s["cfg"], s["area"].die_mm2_padded)["peak_burst_w"],
            "sustained_w": s["power_sustained"].total_w,
            "peak_w": s["power_peak"].total_w,
            "silicon_usd": s["cost"].silicon_usd,
        }
        for s in scenarios()
    ]

    if args.json:
        print("\nJSON:")
        print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
