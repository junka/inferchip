"""First-order area / power / cost model.

Honesty first: every constant here is a published-range estimate for TSMC N5-class
silicon, accurate to roughly +-40%. Treat the outputs as design-scale answers
("is this 60 W or 300 W? is this 70 mm2 or 400 mm2?"), not as tape-out numbers.
Refine each constant with foundry data as it becomes available.

Model structure
---------------
Area   = fabric + L2 SRAM + control + PHYs + misc, then die + yield + cost
Power  = compute dynamic + SRAM dynamic + DRAM + PHY + leakage + clock
Both are computed at *peak* and at *sustained* utilisation, because peak power
sets cooling and sustained power sets the thermal budget the part can ship in.

Two independent constraints bound the fabric area, and we take the max:
  1. MAC-count floor   -- how many multipliers the TOPS number requires
  2. power-density cap -- ~1 W/mm^2 is the most an air-cooled die sustains

That second constraint is why real NPUs are wide and slow rather than narrow and
fast, and it usually dominates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List

__all__ = [
    "TechNode",
    "N5",
    "N4",
    "N6",
    "N7",
    "ChipConfig",
    "gross_dies_per_wafer",
    "yield_murphy",
    "area_estimate",
    "power_estimate",
    "tdp_estimate",
    "cost_estimate",
    "scenarios",
]

MM2 = 1e6  # um^2 per mm^2


# ---------------------------------------------------------------------------
# Technology nodes.  Sources: TSMC published densities, IRDS roadmap, and
# public area/power data from comparable NPU papers (all rounded, all ranges).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TechNode:
    name: str
    # SRAM bitcell area, um^2/bit (published/estimated)
    sram_um2_per_bit: float
    # effective MAC area in a systolic array incl. routing, um^2 per INT8 MAC
    mac_um2: float
    # supply voltage at the operating point, V
    vdd: float
    # practical clock ceiling for a large NPU die, GHz
    f_ghz: float
    # dynamic energy per INT8 MAC, pJ (at vdd)
    e_mac_pj: float
    # leakage at 85 C junction, W/mm^2
    leak_w_per_mm2: float
    # 300 mm wafer cost, USD (2024-2026 market estimates)
    wafer_usd: float
    # defect density, defects/cm^2 (mature-ish process, moderate volume)
    defects_per_cm2: float = 0.09
    # SRAM macro efficiency (macro area / bitcell array area)
    sram_macro_eff: float = 1.60

    def tops_per_mm2_fabric(self, mac_overhead: float = 1.6) -> float:
        """Array-fabric TOPS per mm^2 at this node's clock.

        Includes local SRAM, broadcast wiring, clocking and whitespace via
        ``mac_overhead``; this is fabric density, not whole-chip density.
        """
        macs_per_mm2 = MM2 / self.mac_um2
        tops_per_mm2 = macs_per_mm2 * self.f_ghz * 1e9 * 2 / 1e12
        return tops_per_mm2 / mac_overhead


# mac_um2 is calibrated against SHIPPING silicon, not a synthetic PE layout.
# Two anchors, both pure INT8 systolic/GEMM machines:
#   Groq TSP, 14 nm, 725 mm^2, 750 TOPS INT8  -> 1.03 TOPS/mm^2 whole die
#   NVIDIA A100, N7, 826 mm^2, 624 TOPS INT8  -> 0.76 TOPS/mm^2 whole die
# Whole-die density includes SRAM, NoC and I/O, so the *fabric* can be ~2-3x
# denser than those numbers; the overhead factor below already discounts for it.
# An earlier revision of this file used 58-95 um^2/MAC, which implied 30
# TOPS/mm^2 -- a 6-40x overestimate versus real parts. Do not go back there.
N7 = TechNode("N7", sram_um2_per_bit=0.027, mac_um2=480, vdd=0.80, f_ghz=1.4,
              e_mac_pj=0.46, leak_w_per_mm2=0.060, wafer_usd=9500)
N6 = TechNode("N6", sram_um2_per_bit=0.027, mac_um2=450, vdd=0.80, f_ghz=1.4,
              e_mac_pj=0.43, leak_w_per_mm2=0.055, wafer_usd=12000)
N5 = TechNode("N5", sram_um2_per_bit=0.021, mac_um2=375, vdd=0.75, f_ghz=1.5,
              e_mac_pj=0.32, leak_w_per_mm2=0.045, wafer_usd=16500)
N4 = TechNode("N4", sram_um2_per_bit=0.020, mac_um2=340, vdd=0.75, f_ghz=1.6,
              e_mac_pj=0.30, leak_w_per_mm2=0.042, wafer_usd=18500)


# ---------------------------------------------------------------------------
# Chip configuration
# ---------------------------------------------------------------------------

@dataclass
class ChipConfig:
    name: str = "D1"
    node: TechNode = N5
    peak_tops: float = 1372.0        # dense INT8-equivalent (28 arrays x 49)
    # 512 GB/s: the single-stream 200 tok/s target needs 421 (decode reads
    # 2.106 GB/token at 4 bit). 256 GB/s gives 122. See docs/target.md.
    bw_gbs: float = 512.0            # DRAM bandwidth, GB/s
    dram_gb: float = 128.0           # device DRAM capacity, GB
    sram_mb: float = 64.0            # L2 SRAM
    util_sustained: float = 0.30     # realistic long-run array utilisation
    util_peak: float = 0.95          # best-case burst
    # non-fabric area
    control_area_mm2: float = 10.0   # RISC-V + vector + NoC + DMA
    dram_data_rate_gt_s: float = 8.533   # LPDDR5X-8533 per pin
    lpddr_pj_per_bit: float = 2.5
    pcie_width: int = 8
    pcie_pj_per_bit: float = 5.0
    pcie_area_mm2: float = 5.0
    misc_area_mm2: float = 8.0       # PLL, DFT, IO ring, thermal, decap
    sram_dyn_fraction: float = 0.15  # SRAM dynamic energy / compute energy
    clock_overhead_fraction: float = 0.05
    whitespace: float = 1.10
    # sustained die power density ceiling an air-cooled package can hold
    max_sustained_w_per_mm2: float = 0.9

    # ---- memory technology ------------------------------------------------
    # "lpddr" or "hbm". The two are not interchangeable and the difference is
    # not a constant factor:
    #
    #   LPDDR5X  width scales with bandwidth (BW*8/8.533 GT/s pins), so a fast
    #            interface needs a very wide PHY -- 512 GB/s is 512 bits and
    #            27 mm2. At 8.2 TB/s the same formula demands 7,712 pins.
    #   HBM4E    the PHY is a fixed 2048-bit block per stack, independent of
    #            capacity, and the DRAM dies are in the package rather than on
    #            the logic die. Four stacks cost 5.6 mm2 on the die edge.
    #
    # Before this field existed the model applied the LPDDR formula to every
    # configuration, which made 8.2 TB/s produce a 342 mm2 PHY and 742 W. That
    # is not a parameter error -- it is the formula not applying.
    memory: str = "lpddr"
    # HBM geometry, used only when `memory == "hbm"`.
    hbm_stacks: int = 4
    hbm_phy_mm2_per_stack: float = 1.4     # 2048-bit data + control, die edge
    hbm_pj_per_bit: float = 3.0            # read energy through the PHY

    @property
    def lpddr_phy_width(self) -> int:
        """Data-pin width derived from bandwidth, rounded up to a 32-bit lane.

        LPDDR5X-8533 moves 8.533 GT/s per pin, so width_bits = BW*8 / rate.
        """
        bits = self.bw_gbs * 8e9 / (self.dram_data_rate_gt_s * 1e9)
        return max(32, int(-(-bits // 32) * 32))

    @property
    def arrays(self) -> float:
        """How many 128x128 arrays the TOPS target implies at this node."""
        tops_per_array = 128 * 128 * self.node.f_ghz * 1e9 * 2 / 1e12
        return self.peak_tops / tops_per_array

    @property
    def dram_channels_needed(self) -> int:
        """LPDDR5X channels implied by capacity OR bandwidth, whichever is larger.

        Both constraints are real and they are independent: capacity needs
        ``ceil(dram_gb / 32)`` channels because a JEDEC 64-bit channel holds at
        most 32 GB, and bandwidth needs ``ceil(bw / 68.27)`` because that is
        what a channel delivers. The part builds the larger of the two.

        At the current design point they coincide at 4, which is why 128 GB
        costs no extra pins -- a coincidence worth keeping visible, since it is
        the reason the capacity decision was free.
        """
        per_channel_gb = 32.0                       # LPDDR5X JEDEC cap
        per_channel_gbs = 68.27                     # x64 @ 8533 MT/s
        by_capacity = math.ceil(self.dram_gb / per_channel_gb)
        by_bandwidth = math.ceil(self.bw_gbs / per_channel_gbs)
        return max(by_capacity, by_bandwidth)

    def mac_energy_breakdown(self) -> Dict[str, float]:
        """Energy per TOPS in W/TOPS (= pJ per 2-op) at sustained utilisation."""
        # 1 TOPS = 0.5e12 MAC/s; energy per MAC is e_mac_pj
        return {"w_per_tops": self.node.e_mac_pj / 2.0}


# ---------------------------------------------------------------------------
# Area
# ---------------------------------------------------------------------------

def sram_area_mm2(cfg: ChipConfig, mb: "float | None" = None) -> float:
    node = cfg.node
    mb = cfg.sram_mb if mb is None else mb
    bits = mb * 8 * 1024 * 1024
    return bits * node.sram_um2_per_bit * node.sram_macro_eff / MM2


def fabric_area_mm2(cfg: ChipConfig) -> float:
    """MAC-count floor for the tensor fabric."""
    return cfg.peak_tops / cfg.node.tops_per_mm2_fabric()


def power_density_area_mm2(cfg: ChipConfig, w_per_mm2: "float | None" = None) -> float:
    """Fabric area implied by the package's sustained power-density ceiling.

    This is a *chiplot* constraint, not a physics one: it says the die may not
    dissipate more than ~0.9 W/mm^2 sustained in the target package. When this
    exceeds the MAC-count floor, the design is forced wide-and-slow.
    """
    cap = cfg.max_sustained_w_per_mm2 if w_per_mm2 is None else w_per_mm2
    p_compute = cfg.peak_tops * cfg.node.e_mac_pj / 2.0 * cfg.util_sustained
    return p_compute / cap


def phy_area_mm2(cfg: ChipConfig) -> float:
    """Memory PHY on the logic die, plus PCIe.

    The two technologies are structurally different, not scaled versions of one
    another -- see the `memory` field.
    """
    if cfg.memory == "hbm":
        # Fixed per stack and independent of bandwidth: an HBM stack has a
        # 2048-bit interface no matter how fast it runs or how much it holds.
        mem = cfg.hbm_stacks * cfg.hbm_phy_mm2_per_stack
    else:
        # LPDDR5X: ~0.045 mm^2 per 32-bit data lane, plus CA/clock/DFT logic.
        mem = cfg.lpddr_phy_width / 32 * 1.4
    return mem + cfg.pcie_area_mm2


@dataclass
class AreaResult:
    fabric_floor_mm2: float      # MAC-count floor
    fabric_power_cap_mm2: float  # area implied by the package power ceiling
    fabric_mm2: float            # max of the two: the fabric you actually build
    l2_sram_mm2: float
    control_mm2: float
    phy_mm2: float
    misc_mm2: float
    die_mm2: float          # before whitespace / scribe
    die_mm2_padded: float   # with whitespace, what you quote

    @property
    def binding(self) -> str:
        if self.fabric_floor_mm2 >= self.fabric_power_cap_mm2:
            return "MAC count"
        return "power density"

    def as_dict(self) -> Dict[str, float]:
        return {
            "fabric_floor": self.fabric_floor_mm2,
            "fabric_power_cap": self.fabric_power_cap_mm2,
            "fabric_max": self.fabric_mm2,
            "binding": self.binding,
            "l2_sram": self.l2_sram_mm2,
            "control": self.control_mm2,
            "phy": self.phy_mm2,
            "misc": self.misc_mm2,
            "die": self.die_mm2,
            "die_padded": self.die_mm2_padded,
        }


def area_estimate(cfg: ChipConfig, w_per_mm2: "float | None" = None) -> AreaResult:
    f_floor = fabric_area_mm2(cfg)
    f_cap = power_density_area_mm2(cfg, w_per_mm2)
    fabric = max(f_floor, f_cap)
    l2 = sram_area_mm2(cfg)
    ctrl = cfg.control_area_mm2
    phy = phy_area_mm2(cfg)
    misc = cfg.misc_area_mm2
    die = fabric + l2 + ctrl + phy + misc
    return AreaResult(f_floor, f_cap, fabric, l2, ctrl, phy, misc, die, die * cfg.whitespace)


# ---------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------

@dataclass
class PowerResult:
    compute_w: float
    sram_w: float
    dram_w: float
    phy_w: float
    pcie_w: float
    clock_w: float
    leakage_w: float
    total_w: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "compute": self.compute_w,
            "sram": self.sram_w,
            "dram": self.dram_w,
            "phy": self.phy_w,
            "pcie": self.pcie_w,
            "clock": self.clock_w,
            "leakage": self.leakage_w,
            "total": self.total_w,
        }


def power_estimate(cfg: ChipConfig, util: float, die_mm2: float,
                   dram_pj_per_bit: float = 5.5) -> PowerResult:
    node = cfg.node
    # Every "op" is half a MAC; energy per MAC is e_mac_pj.
    compute = cfg.peak_tops * node.e_mac_pj / 2.0 * util
    sram = compute * cfg.sram_dyn_fraction
    clock = compute * cfg.clock_overhead_fraction

    bits_per_s = cfg.bw_gbs * 1e9 * 8
    if cfg.memory == "hbm":
        # HBM's DRAM energy is per bit through the stack interface; there is no
        # separate on-die PHY energy to add beyond the same interface cost, so
        # the two terms carry the same pJ/bit rather than LPDDR's different
        # pair. The refresh/activate uplift still applies.
        dram = bits_per_s * cfg.hbm_pj_per_bit * 1e-12 * 1.18
        phy = bits_per_s * cfg.hbm_pj_per_bit * 1e-12
    else:
        dram = bits_per_s * dram_pj_per_bit * 1e-12
        # DRAM refresh / activate overhead ~ 18% of streaming power
        dram *= 1.18
        phy = bits_per_s * cfg.lpddr_pj_per_bit * 1e-12

    pcie_bits = cfg.pcie_width * 32e9  # Gen5, 32 GT/s per lane
    pcie = pcie_bits * cfg.pcie_pj_per_bit * 1e-12

    leakage = die_mm2 * node.leak_w_per_mm2

    total = compute + sram + dram + phy + pcie + clock + leakage
    return PowerResult(compute, sram, dram, phy, pcie, clock, leakage, total)


def tdp_estimate(cfg: ChipConfig, die_mm2: float, thermal_util: float = 0.45) -> Dict[str, float]:
    """Three power numbers with distinct meanings, kept separate on purpose.

    ``tdp_w``      -- sustained over seconds; sizes the cooler and the VRM.
    ``peak_burst_w`` -- best-case utilisation for milliseconds; needs VRM and
                        package headroom and *will* be throttled if held.
    ``needs_throttle`` -- whether peak exceeds TDP by more than 1.5x, i.e.
                        whether a DVFS/throttle policy is mandatory.
    """
    tdp = power_estimate(cfg, thermal_util, die_mm2)
    peak = power_estimate(cfg, cfg.util_peak, die_mm2)
    return {
        "tdp_w": tdp.total_w,
        "tdp_compute_w": tdp.compute_w,
        "peak_burst_w": peak.total_w,
        "peak_w_per_mm2": peak.total_w / die_mm2,
        "tdp_w_per_mm2": tdp.total_w / die_mm2,
        "needs_throttle": peak.total_w > 1.5 * tdp.total_w,
    }


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------

def gross_dies_per_wafer(die_mm2: float, wafer_mm: float = 300.0) -> int:
    """Standard dies-per-wafer estimate, including partial-die edge loss.

    DPW = pi*R^2/A - pi*2R/sqrt(2A)

    Checked against known points: 100 mm^2 on 300 mm -> ~640 (actual ~640),
    200 mm^2 -> ~306 (actual ~300).
    """
    import math
    r = wafer_mm / 2.0
    dpw = math.pi * r * r / die_mm2 - math.pi * 2 * r / math.sqrt(2 * die_mm2)
    return max(1, int(dpw))


def yield_murphy(die_mm2: float, defects_per_cm2: float, alpha: float = 3.0) -> float:
    """Negative-binomial (Seeds) yield model; alpha=3 => clustered defects."""
    a_cm2 = die_mm2 / 100.0
    return (1.0 + a_cm2 * defects_per_cm2 / alpha) ** (-alpha)


@dataclass
class CostResult:
    die_mm2: float
    gross_dpw: int
    die_yield: float
    good_dpw: float
    silicon_usd: float
    package_usd: float
    test_usd: float
    total_usd: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "die_mm2": self.die_mm2,
            "gross_dpw": self.gross_dpw,
            "yield": self.die_yield,
            "good_dpw": self.good_dpw,
            "silicon_usd": self.silicon_usd,
            "package_usd": self.package_usd,
            "test_usd": self.test_usd,
            "total_usd": self.total_usd,
        }


def cost_estimate(cfg: ChipConfig, die_mm2: float,
                  package_usd: float = 12.0, test_usd: float = 5.0) -> CostResult:
    dpw = gross_dies_per_wafer(die_mm2)
    y = yield_murphy(die_mm2, cfg.node.defects_per_cm2)
    good = dpw * y
    silicon = cfg.node.wafer_usd / good if good > 0 else float("inf")
    return CostResult(die_mm2, dpw, y, good, silicon, package_usd, test_usd,
                      silicon + package_usd + test_usd)


# ---------------------------------------------------------------------------
# Scenario sweep
# ---------------------------------------------------------------------------

def scenarios() -> List[Dict[str, object]]:
    """The tradeoffs that actually matter, so the numbers are decision-grade."""
    base = dict(peak_tops=1372.0, bw_gbs=256.0, sram_mb=64.0)
    variants = {
        "D1 baseline (3s image, N5)": dict(base, node=N5),
        "D1 relaxed image (6s, N5)": dict(base, node=N5, peak_tops=686.0),
        "D1 128MB SRAM (N5)": dict(base, node=N5, sram_mb=128.0),
        "D1 on N6 (cost play)": dict(base, node=N6),
        "D1 on N4 (perf play)": dict(base, node=N4),
        "D1 half BW (128 GB/s)": dict(base, node=N5, bw_gbs=128.0),
    }
    out = []
    for name, kw in variants.items():
        cfg = ChipConfig(name=name, **kw)
        a = area_estimate(cfg)
        p_sust = power_estimate(cfg, cfg.util_sustained, a.die_mm2_padded)
        p_peak = power_estimate(cfg, cfg.util_peak, a.die_mm2_padded)
        c = cost_estimate(cfg, a.die_mm2_padded)
        out.append({
            "name": name,
            "cfg": cfg,
            "area": a,
            "power_sustained": p_sust,
            "power_peak": p_peak,
            "cost": c,
        })
    return out


if __name__ == "__main__":  # pragma: no cover - CLI convenience alias
    from .area_power_report import main
    raise SystemExit(main())
