"""Does FP4 still buy the L2 rate that justified the 4-bit project?

WHY THIS EXISTS
`docs/hbm4-design-point.md` §1e is where 4-bit enters this design at all. Its
argument is arithmetic: R=2 doubles the array ceiling to 1,656 tok/s but needs
2x the L2 read rate (3,840 B/cyc, 152% of an A100's L2 density), and that is
not buildable in int8. FP4 weights halve the bytes, which puts it at 76% --
"the same headroom int8 + R=1 has today".

That arithmetic counts WEIGHT BITS ONLY. Every cost measured in
`docs/fp4-datapath.md` since was either zero or cheap, with one exception: an MX
block needs a shared exponent, and that exponent travels on the same L2 path
the argument is about. This module re-runs §1e's calculation with it included.
It is a CHECK ON THE PREMISE, not a new design.

WHAT IT FINDS
Small and slightly unfavourable: 4.25 bits/element instead of 4.00, so
fp4 + R=2 lands at 80.8% of the density line rather than 76.0%. "Same headroom
as int8 R=1" becomes 80.8% vs 76.0% -- close, but 4.8 points WORSE than
advertised rather than exactly equal.

That does not change the decision. 80.8% is still under 100%, so 4-bit + R=2
still fits where int8 + R=2 does not. But the number in the design-point doc is
4.00-bit arithmetic and should say so.
"""

from __future__ import annotations

from dataclasses import dataclass

# From §1e, used as the reference so the model reproduces its numbers before it
# is trusted with a new one.
INT8_R1_BYTES_PER_CYCLE = 1920.0
INT8_R1_PCT = 76.0
# int8 R=2 W=2 is 3,840 B/cyc at 152%, which fixes the density line.
DENSITY_LINE = INT8_R1_BYTES_PER_CYCLE / (INT8_R1_PCT / 100.0)


@dataclass(frozen=True)
class Scheme:
    name: str
    weight_bits: float
    exp_bits: float          # per block; 0 for no exponent
    block: int               # 0 for "no block scaling"
    r_split: int

    @property
    def bits_per_element(self) -> float:
        per_block = (self.exp_bits / self.block) if self.block else 0.0
        return self.weight_bits + per_block

    @property
    def l2_bytes_per_cycle(self) -> float:
        """Rate the L2 must supply, relative to §1e's int8 R=1 baseline.

        The split does not change the BYTES per token (each weight is read
        once); it only makes them cross faster, so the rate scales with the
        speedup. That is §1e's own reasoning.
        """
        return (INT8_R1_BYTES_PER_CYCLE
                * (self.bits_per_element / 8.0)
                * self.r_split)

    @property
    def pct_of_density(self) -> float:
        return 100.0 * self.l2_bytes_per_cycle / DENSITY_LINE

    @property
    def buildable(self) -> bool:
        return self.pct_of_density <= 100.0


SCHEMES = [
    Scheme("int8, R=1", 8.0, 0.0, 0, 1),
    Scheme("int8, R=2, W=2", 8.0, 0.0, 0, 2),
    Scheme("fp4, R=2 (exponent free)", 4.0, 0.0, 0, 2),
    Scheme("fp4 + E8M0, R=2", 4.0, 8.0, 32, 2),
    Scheme("fp4 + 4-bit exp, R=2", 4.0, 4.0, 32, 2),
]


def report() -> None:
    print("=" * 74)
    print("Does FP4 still buy the L2 rate §1e justified the project with?")
    print("=" * 74)

    print(f"\n  density line, from §1e's own two points: {DENSITY_LINE:.0f} B/cyc")
    print("  (1,920 B/cyc = 76% and 3,840 = 152%, so the check below has to")
    print("   reproduce those two before anything else is believed)")

    print(f"\n  {'scheme':<26} {'bits/elem':>10} {'B/cyc':>8} "
          f"{'% line':>8}  {'buildable':>9}")
    for s in SCHEMES:
        print(f"  {s.name:<26} {s.bits_per_element:>10.2f} "
              f"{s.l2_bytes_per_cycle:>8.0f} {s.pct_of_density:>7.1f}%  "
              f"{'yes' if s.buildable else 'NO':>9}")

    i8r1, i8r2, free, real, narrow = SCHEMES
    assert abs(i8r1.pct_of_density - 76.0) < 0.05, i8r1.pct_of_density
    assert abs(i8r2.pct_of_density - 152.0) < 0.1, i8r2.pct_of_density

    print("\n  §1e's claim: fp4 + R=2 sits at 76%, the headroom int8 R=1 has.")
    print(f"  Measured:     {real.pct_of_density:.1f}%. The exponent is "
          f"{real.bits_per_element - free.bits_per_element:.2f}")
    print(f"                bits per element, which is "
          f"{real.pct_of_density - free.pct_of_density:.1f} points of density --")
    print("                4.8% more L2 rate, and 4.8 points WORSE than the")
    print("                headroom it was said to match.")

    print("\n  DOES IT CHANGE THE DECISION? No.")
    print(f"    int8 + R=2 is {i8r2.pct_of_density:.0f}% -- still not buildable.")
    print(f"    fp4  + R=2 is {real.pct_of_density:.1f}% -- still under 100%.")
    print("  The premise survives; the number in it was 4.00-bit arithmetic.")

    print("\n  THE NARROW-EXPONENT ROW IS THE INTERESTING ONE")
    print(f"    fp4 + 4-bit exponent: {narrow.pct_of_density:.1f}%")
    print("  That recovers most of the gap, and `make fp4-exp` measured that a")
    print("  4-bit exponent actually suffices on the accuracy model's weights.")
    print("  But it is off the OCP MX spec, so §4i's conclusion applies: worth")
    print("  knowing, probably not worth acting on.")

    print("\n  WHAT THIS DOES NOT SETTLE")
    print("  Whether the exponent travels the L2 path at all. If the loader")
    print("  derives it as the weights stream (a running amax per block is")
    print("  computable in the DMA engine), no exponent crosses L2 and the")
    print("  original 76.0% stands. That is a loader-design choice this module")
    print("  prices but cannot make.")


if __name__ == "__main__":
    report()
