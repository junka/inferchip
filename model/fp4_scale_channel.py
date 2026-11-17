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

    # STOLEN STEPS, NOT ONE PER BLOCK -- and this was wrong in the first version
    # of this model, by exactly the ratio that makes the trick interesting.
    #
    # The `shared` channel sends exponents through the CODE wires on a step the
    # array takes anyway. One stolen step carries `data_bytes` of payload, and a
    # block needs `exp_bytes` of exponents. So the count is the RATIO:
    #
    #     stolen_steps = exp_bytes / data_bytes = exp_bits / code_bits
    #
    # At int8 (8-bit codes, 8-bit exponents) that is exactly 1, which is why the
    # idea looks free. At FP4 the exponent is TWICE the code, so it needs TWO
    # stolen steps -- 6.25% rather than 3.12%.
    #
    # The consequence inverts the naive intuition: FP4 halves the data, and
    # this particular channel gets WORSE because the side-band did not shrink
    # with it.
    stolen_steps = exp_bytes / data_bytes          # = exp_bits / code_bits
    shared_overhead = stolen_steps / block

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
        overhead=shared_overhead,
        note=f"{stolen_steps:.0f} exponent-only step(s) per block",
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
        "code_bits": code_bits,
        "exp_bits": exp_bits,
        "data_bytes": data_bytes,
        "exp_bytes": exp_bytes,
        "stolen_steps": stolen_steps,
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
    print(f"  `shared` needs {r['stolen_steps']:.0f} stolen steps per block, not one:")
    print(f"  an {r['exp_bits']}-bit exponent is {r['exp_bits'] / r['code_bits']:.0f}x "
          f"the {r['code_bits']}-bit code it scales, so a held-back block")
    print("  needs that many steps of wire time. At int8 the ratio is 1 and the")
    print("  trick looks free; at FP4 it is 2 and the cost doubles to 6.25%.")
    print()
    print("  That INVERTS the naive intuition -- halving the data makes this")
    print("  channel worse, because the exponent side-band does not shrink with")
    print("  it. The comparison to keep is against `wide`: 3x the operand wire")
    print("  EVERY cycle, versus 6.25% of the cycles. For a 32-deep block, 6.25%")
    print("  of 32 cycles is 2 cycles, so `shared` is still the cheaper of the")
    print("  two -- but the margin is thinner than the first version claimed.")

    print("\n  WHAT THIS DOES NOT SETTLE")
    print("  Whether the exponent needs 8 bits at all. If real block exponents")
    print("  fit in 4, `shared` needs 1 stolen step instead of 2 and the margin")
    print("  widens back; if they need 8, `wide` becomes more attractive as the")
    print("  block gets shorter. That needs a measurement of real exponents,")
    print("  which this project does not have yet.")


if __name__ == "__main__":
    report()
