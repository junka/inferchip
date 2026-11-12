"""Synthesis-derived MAC area: an independent check on `area_power.mac_um2`.

`area_power.py` assumes **375 µm² per INT8 MAC** at N5, calibrated against
shipping parts (Groq TSP, A100). That calibration is coarse: the constant carries
±40% and it is the single largest term in the die/cost model (76% of the die).

This module turns a real Yosys synthesis of `rtl/mac_pe.sv` into an *independent*
estimate of the same quantity, so the two can be compared:

    generic cell count  ->  transistor count  ->  raw logic area at N5 density
                        ->  apply a routing/clock/whitespace overhead factor

The overhead factor is the uncertain part, and it is stated as a band rather than
a point. The result is that the model's 375 µm²/MAC is **1.5–3× pessimistic**
against published dense arrays, which means the die and cost figures in
`docs/cost.md` are conservative — the safe direction, but worth 1.5–3× on the
largest single term.

Everything here is traceable to `make synth` output. Nothing is invented.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "SynthPeResult",
    "PE_CELLS",
    "PE_DFFS",
    "MUL_CELLS",
    "ACC_CELLS",
    "N5_TRANSISTORS_PER_MM2",
    "OVERHEAD_BAND",
    "pe_transistors",
    "raw_logic_um2",
    "mac_area_band",
    "mac_area_band_sky130",
    "convergent_band",
    "SKY130_PE_UM2",
    "compare_to_model",
    "array_cells",
]


# ---- measured with yosys 0.33, abc 2-input mapping -------------------------
# PE (W_ACC=32), rtl/mac_pe.sv
PE_CELLS = 674
PE_DFFS = 49
MUL_CELLS = 398        # isolated 8x8 signed multiplier
ACC_CELLS = 197        # isolated 32-bit accumulate register

# Array scaling measured exactly linear: 672-704 cells/PE at S=2/4/8.
CELLS_PER_PE_ARRAY = 672

# ---- technology constants --------------------------------------------------
N5_TRANSISTORS_PER_MM2 = 300e6   # TSMC N5 class, published ~292-300

# Routing + clock tree + local SRAM share + whitespace, as a multiple of raw
# logic transistor area. Published dense systolic arrays land at 6-12x; below 6
# is unachievable with real routing, above 12 implies an SRAM-heavy PE.
OVERHEAD_BAND = (6.0, 12.0)

# ---- second, independent estimate from the real Sky130 PDK ----------------
# Yosys cell mix x real Sky130 LEF cell areas (nand2 3.75 um^2, xor2 8.76,
# dfrtp 25.02 ...). Total 5064.9 um^2 per PE at 130 nm.
SKY130_PE_UM2 = 5064.9

# Logic density ratio Sky130 (130 nm) -> N5. Published node-to-node logic
# scaling over that span is ~25-35x; stated as a band for the same reason as
# the overhead factor.
SKY130_TO_N5_DENSITY = (25.0, 35.0)


@dataclass(frozen=True)
class SynthPeResult:
    cells: int
    dffs: int
    transistors: float
    raw_um2: float

    def area_band_um2(self) -> tuple:
        lo, hi = OVERHEAD_BAND
        return self.raw_um2 * lo, self.raw_um2 * hi


# Yosys gate mix for one PE (W_ACC=32), from `make synth`. Kept because the
# transistor count depends on *which* gates, not just how many: an XOR is 2.5x a
# NAND and a mux is 3x. A flat "4 transistors per gate" understates by ~37%.
PE_GATE_MIX = {
    "AND": 122, "NAND": 231, "NOR": 17, "OR": 32, "XOR": 143,
    "XNOR": 43, "MUX": 21, "ANDNOT": 10, "ORNOT": 5, "NOT": 1,
}
PE_DFFS_MEASURED = 49

_TRANSISTORS_PER_GATE = {
    "AND": 6, "NAND": 4, "NOR": 4, "OR": 6, "XOR": 10, "XNOR": 10,
    "MUX": 12, "ANDNOT": 5, "ORNOT": 5, "NOT": 2,
}
_TRANSISTORS_PER_DFF = 22


def pe_transistors() -> float:
    """Transistor count from the PE's actual gate mix.

    This is an estimate on an estimate (abc mapping -> gate mix -> transistors),
    which is why the final answer is a band and not a number.
    """
    comb = sum(n * _TRANSISTORS_PER_GATE[g] for g, n in PE_GATE_MIX.items())
    return comb + PE_DFFS_MEASURED * _TRANSISTORS_PER_DFF


def raw_logic_um2(transistors: float,
                  density_per_mm2: float = N5_TRANSISTORS_PER_MM2) -> float:
    """Area of the transistors alone, before routing or whitespace."""
    return transistors / density_per_mm2 * 1e6


def mac_area_band() -> tuple:
    """Plausible µm² per INT8 MAC at N5, from measured synthesis."""
    tr = pe_transistors()
    raw = raw_logic_um2(tr)
    lo, hi = OVERHEAD_BAND
    return raw * lo, raw * hi


def compare_to_model(model_mac_um2: float = 375.0) -> dict:
    """How the synthesis-derived band compares with the calibrated constant."""
    tr = pe_transistors()
    raw = raw_logic_um2(tr)
    lo, hi = mac_area_band()
    implied_overhead = model_mac_um2 / raw
    return {
        "model_mac_um2": model_mac_um2,
        "pe_cells": PE_CELLS,
        "pe_transistors": tr,
        "raw_logic_um2": raw,
        "band_low_um2": lo,
        "band_high_um2": hi,
        "model_implied_overhead_x": implied_overhead,
        "model_within_band": lo <= model_mac_um2 <= hi,
        "model_pessimism_x": model_mac_um2 / hi,
        "interpretation": (
            "model is conservative (die/cost overstated)"
            if model_mac_um2 > hi else
            "model is aggressive (die/cost understated)"
            if model_mac_um2 < lo else
            "model inside the synthesis-derived band"
        ),
    }


def mac_area_band_sky130() -> tuple:
    """Plausible um^2/MAC at N5 from real Sky130 cell areas.

    Independent of `mac_area_band()`: that goes generic gates -> transistors ->
    density; this goes generic gates -> *real PDK cell areas* -> node scaling.
    Two different paths to the same physical quantity.
    """
    lo_scale, hi_scale = SKY130_TO_N5_DENSITY
    return SKY130_PE_UM2 / hi_scale, SKY130_PE_UM2 / lo_scale


def convergent_band() -> tuple:
    """Intersection of both estimates -- what the evidence actually supports."""
    a_lo, a_hi = mac_area_band()
    b_lo, b_hi = mac_area_band_sky130()
    return max(a_lo, b_lo), min(a_hi, b_hi)


def array_cells(side: int, cells_per_pe: int = CELLS_PER_PE_ARRAY) -> int:
    """Generic cell count for an S x S array (measured linear to S=8)."""
    return side * side * cells_per_pe
