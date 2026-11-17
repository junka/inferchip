"""Can the loader derive an MX block exponent, or must it be stored?

WHY THIS EXISTS
`model/fp4_l2_rate.py` found that including the block exponent moves §1e's
fp4 + R=2 figure from 76.0% to 80.8%, and it named one escape: if the loader
could DERIVE the exponent from the weights as they stream, nothing extra would
cross L2 and 76.0% would stand. It priced that but could not decide it.

THE ANSWER IS NO, AND IT IS PROVABLE IN ONE LINE OF ARITHMETIC
An MX block scale is a power of two, so the codes are `value / scale`. Choose
two blocks whose entries differ by an EXACT power of two -- 1.0 and 128.0, say.
Then they scale to the SAME codes:

    block A: 1.0 / 0.25  = 4     (code 0100)
    block B: 128.0 / 32  = 4     (code 0100)

Bit-identical codes, exponents two apart. So no function of the CODES can
recover the exponent: the information simply is not there. The exponent is not
a derived quantity, it is the other half of the representation.

WHAT THE ESCAPE WOULD REQUIRE
Deriving it needs the UNQUANTISED weights. A loader doing that would have to
hold fp16/bf16 weights, i.e. 16 bits per element streaming through L2 -- four
times int8, which is far worse than the 0.25 bits the exponent costs. The
escape is not merely unavailable, it is the opposite direction.
"""

from __future__ import annotations

import numpy as np

from model.precision import FP4_E2M1, quant_blockfloat


def exponentials_are_lost_by_quantisation() -> dict:
    """Two blocks an exact power of two apart come back with identical codes."""
    block = 32
    lo, hi = 1.0, 128.0        # 128x == 2**7, an exact power of two

    x = np.concatenate([np.full(block, lo), np.full(block, hi)])
    codes, scales = quant_blockfloat(x, FP4_E2M1, block, scale_fmt="pow2")

    c_lo, c_hi = codes[:block], codes[block:]
    s_lo, s_hi = float(scales[0]), float(scales[1])

    return {
        "codes_identical": bool(np.array_equal(c_lo, c_hi)),
        "code_value": float(c_lo[0]),
        "exp_lo": float(np.log2(s_lo)),
        "exp_hi": float(np.log2(s_hi)),
        "exp_gap": float(np.log2(s_hi) - np.log2(s_lo)),
        "magnitude_ratio": hi / lo,
    }


def report() -> None:
    print("=" * 74)
    print("Can the loader derive the block exponent? No -- and here is why")
    print("=" * 74)

    r = exponentials_are_lost_by_quantisation()

    print("\n  Two blocks, 32 elements each, every element constant:")
    print("    block A: all 1.0")
    print("    block B: all 128.0   (128x apart == 2**7)")
    print("\n  After MX quantisation:")
    print(f"    A: code {r['code_value']:.0f} at exponent 2^{r['exp_lo']:.0f}")
    print(f"    B: code {r['code_value']:.0f} at exponent 2^{r['exp_hi']:.0f}")
    print(f"    codes identical: {r['codes_identical']}")
    print(f"    magnitude ratio {r['magnitude_ratio']:.0f} lives entirely in "
          f"a {r['exp_gap']:.0f}-bit exponent gap")

    print("\n  THE CONSEQUENCE")
    print("  No function of the codes can recover the exponent: A and B have")
    print("  bit-identical codes and differ by 128x. The exponent is not a")
    print("  derived quantity, it is the other half of the representation.")

    print("\n  AND THE ESCAPE IS WORSE THAN THE COST")
    print("  Deriving it needs the UNQUANTISED weights: 16 bits/element of")
    print("  fp16 crossing L2 -- 4x int8 to save the 0.25 bits the exponent")
    print("  costs. The loader cannot be the thing that computes it.")

    print("\n  SO `make fp4-l2`'s 80.8% IS THE REAL NUMBER")
    print("  The 76.0% figure in hbm4-design-point §1e assumed the exponent")
    print("  was free; it is 0.25 bits/element and must be stored, not derived.")

    print("\n  WHAT THIS STILL DOES NOT SETTLE")
    print("  WHERE it is stored. It could ride beside the codes (crossing L2")
    print("  with them, 80.8%) or live in a separate exponent tensor read once")
    print("  per token. Both cross L2 the same distance per token -- weights are")
    print("  re-read every token at batch 1 -- so the rate is the same either")
    print("  way. Layout is a DMA question, not a bandwidth one.")


if __name__ == "__main__":
    report()
