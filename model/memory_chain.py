"""The full memory chain: L1 -> L2 -> device DRAM -> DMA -> host.

Why this module exists
----------------------
L2 was about to be designed on its own, from a capacity number (64 MB) that was
itself chosen from a working-set estimate. That is backwards. L2's specification
is *derived* from the two things either side of it, and both of those were still
moving:

  upstream   the tiling choice moves required L2 read bandwidth 7x
             (0.20 TB/s cached weights vs 1.44 TB/s uncached)
  downstream the DMA engine and DRAM arbitration do not exist yet, so there is
             no contract for L2 to satisfy

So the answer to "should L2 be designed now?" is: **its interface contract
should be, its internals should not.** This module computes the numbers that
contract has to contain, and marks which of them are still free variables.

The structural finding
----------------------
The chain is not one path. It is two, sharing device DRAM:

  COMPUTE PATH   DRAM <-> L2 <-> L1      per token, latency-critical,
                                         256 GB/s class
  LOADING PATH   host -> PCIe -> DRAM    per boot, bulk, best-effort,
                                         32 GB/s

They have opposite requirements and must not share an arbitration policy
naively. PCIe is a *loading* interface, not a compute-path interface: one
token's activation is ~5 KB, so at 50 tok/s the hot path moves 250 KB/s over
it -- nothing. What PCIe cannot do is stream weights per token.

That is not a preference, it is arithmetic: decode reads 4.21 B active params
per token, which at 4 bit is 2.1 GB per token. Even 10 tok/s needs 21 GB/s of
weight traffic; 50 tok/s needs 105 GB/s. PCIe gives 32.

Run:  python3 -m model.memory_chain
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .cycles import ArrayConfig
from .l2 import l2_bandwidth
from .workload import build_dit, build_moe_llm

__all__ = [
    "Hop",
    "chain_hops",
    "host_streaming_verdict",
    "load_time_s",
    "dram_capacity_conflict",
    "l2_spec_range",
    "design_readiness",
    "link_options",
    "GB",
]

GB = 1e9


@dataclass
class Hop:
    name: str
    bytes_per_cycle: float
    gbs: float
    latency_ns: float
    role: str
    built: str            # "RTL", "model", "assumption"


def chain_hops(n_arrays: int = 28, clock_ghz: float = 1.5,
               pcie_lanes: int = 8, dram_gbs: float = 256.0,
               cached_weights: bool = True) -> List[Hop]:
    """Every hop in the chain, in B/cycle at the compute clock.

    `bytes_per_cycle` here is *demand*, not capability, except for DRAM and
    PCIe where the part fixes it. That distinction matters: DRAM at 256 GB/s is
    a capability, and the hierarchy never actually needs all of it at this
    tiling -- which is why L2 cannot be sized from bandwidth.
    """
    a = ArrayConfig(clock_ghz=clock_ghz)
    fb = clock_ghz * 1e9
    l2 = l2_bandwidth(n_arrays=n_arrays, side=a.side, k_block=256,
                      m_tokens=1560, clock_ghz=clock_ghz,
                      local_sram_bytes=192 * 1024, weight_bits=4.0,
                      act_bits=8.0, cache_weights=cached_weights)
    return [
        Hop("registers -> L1", a.sram_bytes_per_cycle * n_arrays,
            a.sram_bytes_per_cycle * n_arrays * fb / GB,
            0.5, "feed the array every cycle", "RTL"),
        Hop("L2 -> L1", l2.bytes_per_cycle, l2.tb_per_s * 1e3,
            15.0, "refill the local buffers", "model"),
        Hop("DRAM -> L2", dram_gbs * GB / fb, dram_gbs,
            100.0, "prefetch ahead of the arrays", "model"),
        Hop("PCIe -> DRAM", pcie_lanes * 32e9 / 8 / fb,
            pcie_lanes * 32e9 / 8 / GB,
            500.0, "load weights once per boot", "assumption"),
    ]


def host_streaming_verdict(weight_bits: float = 4.0,
                           tok_per_s=(10, 30, 50),
                           pcie_gbs: float = 32.0) -> Dict[str, object]:
    """Can decode stream weights from host memory instead of holding them?

    No, and by a wide margin. This is the calculation that justifies the 24 GB
    of device DRAM: without weight residency the part cannot run at any useful
    rate, and the PCIe requirement would be several times a full x16 Gen5 link
    for a single accelerator.
    """
    llm = build_moe_llm()
    active = llm.active_params()
    per_token = active * weight_bits / 8.0
    rows = []
    for tps in tok_per_s:
        need = per_token * tps
        rows.append({
            "tok_per_s": tps,
            "gbs_required": need / GB,
            "fits_pcie": need <= pcie_gbs * GB,
            "shortfall_x": need / (pcie_gbs * GB),
        })
    return {
        "active_params": active,
        "bytes_per_token": per_token,
        "pcie_gbs": pcie_gbs,
        "rows": rows,
        "verdict": "weights must be device-resident",
    }


def load_time_s(weight_bits: float = 4.0, pcie_gbs: float = 32.0) -> Dict:
    """Time to load both models over PCIe, once per boot."""
    llm = build_moe_llm()
    dit = build_dit()
    total = (llm.total_params() + dit.total_params()) * weight_bits / 8.0
    return {
        "weights_gb": total / GB,
        "seconds": total / (pcie_gbs * GB),
        "fits_device_dram_24gb": total / GB <= 24.0,
    }


def dram_capacity_conflict(weight_bits: float = 4.0,
                           device_gb: float = 128.0,
                           pcie_gbs: float = 32.0) -> Dict[str, object]:
    """Do both models fit in device DRAM at once?

    They did not when the device had 24 GB: 19.1 + 8.2 = 27.3 GB at 4 bit,
    short by 3.3 GB. Each number was right on its own -- the 24 GB was chosen
    while only the LLM was being sized, and the DiT was added later without
    re-summing. That is the classic shape of this error: every term correct,
    the total wrong.

    Resolved 2026-11-12 by moving to 128 GB, which is the largest capacity the
    existing 4-channel LPDDR5X interface can hold -- so it costs no new pins.
    The function keeps the 24 GB option visible because a part with that
    capacity would face these tradeoffs, and a future cost-reduced variant
    might revisit it.
    """
    llm = build_moe_llm()
    dit = build_dit()
    llm_gb = llm.total_params() * weight_bits / 8.0 / GB
    dit_gb = dit.total_params() * weight_bits / 8.0 / GB
    total = llm_gb + dit_gb
    return {
        "llm_gb": llm_gb,
        "dit_gb": dit_gb,
        "total_gb": total,
        "device_gb": device_gb,
        "fits": total <= device_gb,
        "shortfall_gb": max(0.0, total - device_gb),
        "headroom_gb": max(0.0, device_gb - total),
        "swap_cost_s": min(llm_gb, dit_gb) * GB / (pcie_gbs * GB),
        "stream_dit_s": dit_gb * GB / (pcie_gbs * GB),
        "fits_at_24gb": total <= 24.0,
    }


def l2_spec_range(n_arrays: int = 28) -> List[Dict]:
    """L2's required read bandwidth, for both tiling policies.

    The 7x spread is the reason L2 cannot be specified in isolation: its
    bandwidth is a *consequence* of whether the weight slice is held across
    M-tiles, which is a scheduling decision made above it.
    """
    rows = []
    for cache in (True, False):
        bw = l2_bandwidth(n_arrays=n_arrays, side=128, k_block=256,
                          m_tokens=1560, local_sram_bytes=192 * 1024,
                          weight_bits=4.0, act_bits=8.0, cache_weights=cache)
        rows.append({
            "policy": "weights held across M-tiles" if cache
                      else "weights re-read per M-tile",
            "bytes_per_cycle": bw.bytes_per_cycle,
            "tb_per_s": bw.tb_per_s,
            "power_w": bw.power_w,
        })
    return rows


def link_options(weight_bits: float = 4.0, tok_per_s: float = 50.0) -> List[Dict]:
    """Host links, what each buys, and whether it changes any decision.

    The honest framing: this link is on the *loading* path, not the compute
    path. Faster links only shorten a once-per-boot load, so the choice is
    driven by IP availability and by multi-die ambitions, not by bandwidth
    for inference.

    The one case where link bandwidth *does* change the architecture: if it is
    fast enough, weights could live on the host and stream per token. That
    needs the active parameter set per token x the token rate, and only
    Gen6 x16 / NVLink-class links clear it -- at which point the part is no
    longer a self-contained accelerator, and PCIe's ubiquity is worth more than
    the bandwidth it gives up.
    """
    llm = build_moe_llm()
    dit = build_dit()
    total_bytes = (llm.total_params() + dit.total_params()) * weight_bits / 8.0
    active_per_token = llm.active_params() * weight_bits / 8.0
    need = active_per_token * tok_per_s

    # (name, payload GB/s per direction, notes)
    links = [
        ("PCIe Gen5 x8", 31.1, "current spec: ubiquitous, licensable"),
        ("PCIe Gen5 x16", 62.1, "2x, same IP, more lanes"),
        ("PCIe Gen6 x16", 121.0, "PAM4 + FEC; controller IP is newer/rarer"),
        ("CXL 3.0 x16", 121.0, "same PHY as Gen6; coherent memory semantics"),
        ("NVLink 4", 450.0, "NVIDIA-proprietary: not licensable"),
        ("NVLink 5", 900.0, "as above, and needs their switch"),
        ("Ethernet 800G", 100.0, "packetised: 2-5 us latency, needs NIC IP"),
    ]
    rows = []
    for name, gbs, note in links:
        rows.append({
            "name": name,
            "gbs": gbs,
            "load_s": total_bytes / (gbs * GB),
            "enables_host_resident": gbs * GB >= need,
            "note": note,
        })
    return rows


def design_readiness() -> List[Dict[str, str]]:
    """Which chain elements are settled, derived, or blocked -- and by what.

    This is the actual answer to "design L2 now or the whole chain at once":
    you design the *contract* now (blocked items become interface fields) and
    the *internals* when what blocks them is resolved.
    """
    return [
        {"element": "L1 local SRAM", "status": "BUILT",
         "value": "512 B/cyc/array, 192 KB",
         "blocked_by": "--"},
        {"element": "L1 <- L2 refill port", "status": "DECIDED",
         "value": "structured: loader writes non-active buffer",
         "blocked_by": "--"},
        {"element": "L2 capacity", "status": "DECIDED",
         "value": "64 MB",
         "blocked_by": "-- (chosen for reuse distance, not latency)"},
        {"element": "L2 read bandwidth", "status": "DEPENDS",
         "value": "0.20-1.44 TB/s",
         "blocked_by": "tiling policy: are weights held across M-tiles?"},
        {"element": "L2 banking / prefetch depth", "status": "BLOCKED",
         "value": "--",
         "blocked_by": "scheduler model (what to prefetch, how far ahead)"},
        # SUPERSEDED, and worth saying so rather than editing silently: this
        # table said "DECIDED 24 GB / 256 GB/s" for a long time after both were
        # replaced. 24 GB was 3.3 GB short once LLM and DiT were counted
        # together (docs/capacity-plan.md); 256 GB/s was the LPDDR5X interface,
        # replaced by HBM4E at 8.2 TB/s (docs/hbm4-design-point.md).
        #
        # A stale row marked DECIDED is worse than a stale default: a default
        # is visibly a parameter, whereas this reads as settled state.
        {"element": "DRAM capacity", "status": "DECIDED",
         "value": "256 GB (HBM4E, 4 x 64 GB)",
         "blocked_by": "-- (whole model at 4 bit is 19.1 GB; the HBM4E stack "
                       "count fixes capacity at 256 GB)"},
        {"element": "DRAM bandwidth", "status": "DECIDED",
         "value": "8.2 TB/s (HBM4E, 4 stacks)",
         "blocked_by": "-- (superseded the 256 GB/s LPDDR5X interface)"},
        {"element": "DMA descriptors / engine", "status": "BLOCKED",
         "value": "--",
         "blocked_by": "L2 <-> DRAM transfer contract"},
        {"element": "PCIe", "status": "DECIDED",
         "value": "8 lanes Gen5 = 32 GB/s",
         "blocked_by": "-- (loading path only; 0.85 s per boot)"},
        {"element": "host memory role", "status": "DECIDED",
         "value": "cold storage for weights only",
         "blocked_by": "-- (streaming weights fails by 3-7x)"},
    ]


def main() -> int:
    print("=" * 78)
    print("The full memory chain: L1 -> L2 -> DRAM -> DMA -> host")
    print("=" * 78)

    print("\n-- 1. the chain, in bytes/cycle at 1.5 GHz --")
    hops = chain_hops()
    print(f"\n  {'hop':<18} {'B/cyc':>10} {'GB/s':>10} {'latency':>9}  "
          f"{'source':<11} role")
    for h in hops:
        print(f"  {h.name:<18} {h.bytes_per_cycle:>10.1f} {h.gbs:>10.1f} "
              f"{h.latency_ns:>7.0f}ns  {h.built:<11} {h.role}")

    print("\n  Two orders of magnitude from L1 to L2, and 8x from DRAM to PCIe.")
    print("  That gradient is the hierarchy. It also means the chain is not one")
    print("  path -- see 2.")

    print("\n-- 2. it is two paths, not one --")
    print("\n  COMPUTE PATH   DRAM <-> L2 <-> L1     per token, latency-critical")
    print("  LOADING PATH   host -> PCIe -> DRAM   per boot, bulk, best-effort")
    print("\n  They share device DRAM and have opposite requirements. Sharing an")
    print("  arbitration policy naively means a weight load can starve a decode")
    print("  step, or a decode burst can starve a model load for minutes.")
    print("\n  PCIe is a *loading* interface. One token's activation is ~5 KB, so")
    print("  the hot path moves ~250 KB/s across it at 50 tok/s. It carries")
    print("  nothing during inference.")

    print("\n-- 3. why the weights must be device-resident --")
    v = host_streaming_verdict()
    print(f"\n  active params {v['active_params'] / GB:.2f} B "
          f"-> {v['bytes_per_token'] / GB:.2f} GB read per token at 4 bit")
    print(f"\n  {'tok/s':>6} {'GB/s needed':>12} {'PCIe 32 GB/s':>14}")
    for r in v["rows"]:
        verdict = "OK" if r["fits_pcie"] else f"FAIL {r['shortfall_x']:.0f}x"
        print(f"  {r['tok_per_s']:>6} {r['gbs_required']:>12.1f} {verdict:>14}")
    print(f"\n  Verdict: {v['verdict']}. That is what the 24 GB is for.")

    print("\n-- 4. loading time, and a capacity conflict --")
    lt = load_time_s()
    print(f"\n  both models @4 bit  {lt['weights_gb']:.1f} GB")
    print(f"  over PCIe 32 GB/s   {lt['seconds']:.2f} s (once per boot)")

    cc = dram_capacity_conflict()
    print(f"\n  LLM {cc['llm_gb']:.1f} GB + DiT {cc['dit_gb']:.1f} GB = "
          f"{cc['total_gb']:.1f} GB")
    print(f"  device DRAM          {cc['device_gb']:.0f} GB")
    if cc["fits"]:
        print(f"  fits, with {cc['headroom_gb']:.1f} GB of headroom.")
    else:
        print(f"  DOES NOT FIT -- short by {cc['shortfall_gb']:.1f} GB.")
    print(f"\n  This was a real conflict at the original 24 GB spec "
          f"({'fits' if cc['fits_at_24gb'] else 'did not fit'}).")
    print(f"  Each number was right alone: 24 GB was chosen while only the LLM")
    print(f"  was being sized, and the DiT was added later without re-summing.")
    print(f"  Resolved to 128 GB, which is the largest capacity the existing")
    print(f"  4-channel interface can hold -- so no new pins. See D8 and")
    print(f"  docs/capacity-plan.md.")

    print("\n-- 5. L2's spec is not a free variable --")
    print(f"\n  {'tiling policy':<32} {'B/cyc':>9} {'TB/s':>8} {'W':>7}")
    for r in l2_spec_range():
        print(f"  {r['policy']:<32} {r['bytes_per_cycle']:>9.1f} "
              f"{r['tb_per_s']:>8.2f} {r['power_w']:>7.1f}")
    print("\n  A 7x spread, decided entirely by whether a weight slice is held")
    print("  across M-tiles. That is a scheduler decision. L2 cannot be sized")
    print("  until that decision is made -- which is why building L2 first")
    print("  would mean building it twice.")

    print("\n-- 6. what to design now --")
    print(f"\n  {'element':<26} {'status':<9} value / blocker")
    for r in design_readiness():
        val = r["value"] if r["blocked_by"].startswith("--") \
            else f"[blocked] {r['blocked_by']}"
        print(f"  {r['element']:<26} {r['status']:<9} {val}")

    print("\n-- 7. is a faster host link worth it? --")
    lo = link_options()
    print(f"\n  {'link':<15} {'GB/s':>7} {'load both':>10} "
          f"{'host-resident?':>15}  note")
    for r in lo:
        print(f"  {r['name']:<15} {r['gbs']:>7.1f} {r['load_s']:>9.2f}s "
              f"{'yes' if r['enables_host_resident'] else 'no':>15}  "
              f"{r['note']}")
    print("\n  Read the middle column: every option reduces a *once-per-boot*")
    print("  load. NVLink5 turns 0.85 s into 0.03 s and nothing else changes,")
    print("  because inference does not read host memory.")
    print("\n  Only the last column would change the architecture -- keeping")
    print("  weights on the host and streaming them per token -- and it needs")
    print("  ~105 GB/s at 50 tok/s. Gen6 x16 and NVLink clear that; PCIe Gen5")
    print("  x16 does not, and 50 tok/s on Gen5 x8 would need 3.3x.")
    print("\n  But buying that means giving up what PCIe is for: being on every")
    print("  motherboard, in every server, with a driver stack that already")
    print("  exists. The bandwidth is not the binding constraint on this link")
    print("  -- ubiquity is the requirement.")
    print("\n  AND the IP constraint decides it: NVLink is not licensable to a")
    print("  third party. CXL uses the same PHY as PCIe and buys nothing here")
    print("  (coherent memory is irrelevant when the host is cold storage).")
    print("  Ethernet is slower in latency for a use that is latency-critical")
    print("  only during load. A custom SerDes is not a realistic solo build.")

    print("\n  Design the CONTRACT now, the INTERNALS later.")
    print("\n  The contract is a descriptor: source region, destination buffer,")
    print("  length, completion tag. It covers host->DRAM and DRAM->L2, which")
    print("  are genuine DMA with real addressing.")
    print("\n  It does NOT cover L2->L1, and that is worth being precise about:")
    print("  tile_sram's load port already exists in RTL and is driven by the")
    print("  compute schedule, not by a descriptor queue -- the loader writes a")
    print("  non-active buffer and the array adopts it at start. There is no")
    print("  tag, because there is nothing to wait on. Forcing it into the DMA")
    print("  model would add a mechanism where the hardware needs none.")
    print("\n  So: unify the DRAM-path descriptors, not all three paths.")
    print("\n  Blocked on a scheduler model, not on hardware:")
    print("    - L2 banking and prefetch depth  (needs: what to prefetch)")
    print("    - DMA engine sizing              (needs: the transfer contract)")
    print("    - expert-gather strategy         (needs: MoE routing behaviour)")
    print("\n  None of those can be resolved by writing RTL, because none of")
    print("  them is a hardware question yet. They are all 'what does the")
    print("  software ask for', and the software does not exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
