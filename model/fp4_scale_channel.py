"""How should the block exponent reach the array? Three channels, measured.

THE GAP THIS FILLS
`rtl/tile_sram.sv` stores and delivers 4-bit e2m1 codes, and `rtl/fp4_array.sv`
needs a block exponent per lane per operand. Nothing carries it yet. That is the
last missing wire between the feeder and the array, and it is not obvious how to
route because the two halves of the requirement pull opposite ways:

  * AS A WIRE it is expensive. An 8-bit E8M0 exponent per lane per operand is
    TWICE the width of the 4-bit code it scales, so a full side-band channel
    is 3x the data traffic (data 128 B/step, data+exponents 384 B/step at
    S=128).

  * AS INFORMATION it is nearly free. An exponent is constant for a whole
    microscaling block, i.e. 32 consecutive reduction indices, so per k-block
    the exponents are 1/32 the size of the codes they describe.

So the question is whether to pay 3x the wire, or to spend throughput sending
the same information more slowly. This module prices all three options.

OPTIONS
  "wide"    one 8-bit exponent wire per lane per operand, always valid.
  "shared"  one extra step per microscaling block, sending exponents through
            the code wires (which are idle on that step anyway).
  "hold"    wide wires but driven only on block boundaries; same width as
            "wide", so it saves switching power, not area. Included because it
            is the option people assume is a third thing when it is not.

All three are correct in hardware. The only difference is what they cost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Channel:
    name: str
    wire_bytes: float        # bytes of wire per array step, both operands
    area_kb: float           # register/wire state at S=128
    overhead: float          # fractional throughput cost
    note: str

    @property
    def bytes_per_cycle(self) -> float:
        return self.wire_bytes


def analyse(side: int = 128, block: int = 32, code_bits: int = 4,
            exp_bits: int = 8) -> dict:
    """Price the three ways to deliver a block exponent, at one array size."""
    # Per step the feeder presents one code and one exponent per lane, for each
    # of the two operands (A activations, B weights).
    data_bytes = 2 * side * code_bits / 8.0
    exp_bytes = 2 * side * exp_bits / 8.0

    # Exponents per k-block: one per block, per lane, per operand.
    n_blocks_per_kblock = math.ceil(256 / block)      # K_BLOCK=256 default
    exp_state_bits = 2 * side * n_blocks_per_kblock * exp_bits

    wide = Channel(
        "wide",
        wire_bytes=data_bytes + exp_bytes,
        area_kb=exp_state_bits / 8 / 1024,
        overhead=0.0,
        note="every step carries both codes and exponents",
    )
    shared = Channel(
        "shared",
        wire_bytes=data_bytes,       # exponents ride the code wires
        area_kb=exp_state_bits / 8 / 1024,
        overhead=1.0 / block,        # one stolen step per block
        note="one exponent-only step per microscaling block",
    )
    hold = Channel(
        "hold",
        wire_bytes=data_bytes + exp_bytes,
        area_kb=exp_state_bits / 8 / 1024,
        overhead=0.0,
        note="wide wires, driven only at boundaries: saves power, not area",
    )

    return {
        "side": side,
        "block": block,
        "data_bytes": data_bytes,
        "exp_bytes": exp_bytes,
        "channels": [wide, shared, hold],
    }


def report(side: int = 128) -> None:
    print("=" * 74)
    print("How the FP4 block exponent reaches the array")
    print("=" * 74)

    r = analyse(side=side)
    print(f"\n  per array step at S={r['side']}:")
    print(f"    codes (both operands)     {r['data_bytes']:>7.0f} B")
    print(f"    exponents (both operands) {r['exp_bytes']:>7.0f} B"
          f"   <- {r['exp_bytes'] / r['data_bytes']:.1f}x the codes")
    print(f"\n  {'channel':<8} {'B/step':>8} {'vs data':>9} "
          f"{'overhead':>10}  note")
    for c in r["channels"]:
        print(f"  {c.name:<8} {c.wire_bytes:>8.0f} "
              f"{c.wire_bytes / r['data_bytes']:>8.2f}x "
              f"{c.overhead:>9.2%}  {c.note}")

    print(f"\n  EXPONENT STATE at S={side}, K_BLOCK=256, block={r['block']}:")
    print(f"    {r['channels'][0].area_kb:.0f} KB of hold registers")
    print(f"    (the accumulator state for the same array is 128 KB, §4e)")

    print("\n  THE CHOICE")
    print("  `wide` costs 3x the operand wire for a value that changes once per")
    print("  32 steps. `shared` costs 3.1% throughput and no extra wire. `hold`")
    print("  is not a third option -- it is `wide` with a switching saving.")
    print("  A 3x wire is a routing and power problem that persists every cycle;")
    print("  3.1% is a number already budgeted elsewhere in this project. So the")
    print("  recommendation is `shared`, and the reason it is cheap is the same")
    print("  reason §4f's rescale was cheap: the block boundary is rare.")

    print("\n  WHAT THIS DOES NOT SETTLE")
    print("  Whether a stolen step per block is even NEEDED -- if the exponent")
    print("  range in practice fits in 4 bits, E8M0's 8 bits are wasteful and a")
    print("  narrow wide-wire becomes competitive. That needs a measurement of")
    print("  real block exponents, which this project does not have yet.")


if __name__ == "__main__":
    report()
