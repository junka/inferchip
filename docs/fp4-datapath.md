# The 4-bit datapath: what it actually touches

`docs/hbm4-design-point.md` §1e lands on a specific conclusion: at int8 the
GEMV K-split's array gain (910 → 1,656 tok/s) needs **152% of a shipping L2's
density**, and 4-bit weights halve that rate to 76%. So 4-bit is not "a faster
MAC" — it is **what makes R=2 affordable**.

This is the impact list, written before any code. Nothing here is a design
decision; it is the set of things that have to be decided and the places that
will break.

## 1. What already exists

`model/precision.py` is a **complete numeric contract**, and this is the single
most important fact in this document — it cuts the project roughly in half:

| already built | detail |
|---|---|
| format definitions | FP16, BF16, FP8 e4m3/e5m2, FP6 e3m2/e2m3, **FP4 e2m1** |
| rounding | round-to-nearest-even, never truncation |
| saturation | to max-finite; no NaN propagation out of a quantizer |
| subnormals | shared minimum exponent |
| scaling | per-tensor, per-channel, per-*block* (MX microscaling), int4-per-group |
| tests | `tests/test_precision.py` |

Verified in this session: `quant_blockfloat(x, FP4_E2M1, block=4)` returns
per-block scales (0.417, 1.0) and dequantised values, which is MXFP4 behaviour.

So the *reference* side of the numeric contract exists and is tested. What does
not exist is any RTL that implements it.

## 2. What breaks in RTL

Three files carry the datapath, and every one of them is `signed [7:0]`:

| file | what it holds | why it breaks |
|---|---|---|
| `mac_pe.sv` | `a_in`, `b_in`, `prod = a_in * b_in` | int8 × int8 → int16 is exact. **FP4 × FP4 is not a multiply of two codes** — e2m1 has 16 values, and a product needs decode-to-value, multiply, re-encode or accumulate in a wider fixed-point |
| `sys_array.sv` | `a_h/b_v` mesh wires, `[7:0]` | the whole interconnect is one byte wide per lane |
| `tile_sram.sv` | `WORD_W = 8 * LD_WAYS` words | storage is byte-granular; nibbles pack 2 per byte, which changes the read mux |

18 occurrences across those three: 12 `signed [7:0]` and 6 `[8*S` port widths.

**The multiplier is the real question, not the width.** Three candidate
datapaths, in ascending cost:

1. **int4 × int4 → int32** — symmetric, per-group scale, exact product. Closest
   to the existing PE: the multiply stays exact, only the width changes. Does
   *not* match `model/precision.py`'s FP4 path.
2. **FP4 e2m1 with a shared block exponent (MXFP4)** — what `precision.py`
   models. Requires decode → multiply → accumulate in fixed point, then a
   per-block rescale. This is the one the numeric contract already describes.
3. **Mixed: FP4 weights, int8/FP8 activations** — the actual design point
   (`weight_bits=4.0, act_bits=8.0`). Two different decode paths in one PE.

**The choice in (1) vs (2) decides whether `model/precision.py` is the contract
or a parallel universe.** That is the first decision to make, and it should be
made explicitly rather than by whoever writes the multiplier.

## 3. What breaks in the model

Cheaper than RTL, but it determines whether the 4-bit claim is real:

- `TileConfig.a_bpv/b_bpv` already take `weight_bits` / `act_bits`, so byte
  counts follow. That part works.
- **`mac_pe` is assumed exact** and a bit-exact test asserts it
  (`sim/test_array_layer.py`, `test_array_tile.py`, and six others compare
  drained rows to a Python golden model `==`). A float datapath makes those
  comparisons *approximate*, so they need a tolerance and a stated one — not a
  loosened `==` with no reasoning.
- **No model currently computes the accuracy question**: what does MXFP4 do to
  a 40B MoE's output versus int8? `precision.py` can quantise, but nothing
  chains quantise → GEMM → compare end to end.

## 4. The test surface, counted

| kind | count | consequence |
|---|---|---|
| RTL benches comparing exact values | 15 test modules, 9 sim targets, ~47 configurations | every bit-exact assertion becomes approximate |
| `tests/test_precision.py` | passes today | unchanged — it tests formats, not a datapath |
| `model/precision.py` | no changes needed | it is already the reference |

The RTL benches are the cost. `make sim-all` and the eleven `sim-*` targets
assert `==` against golden models; a float datapath needs a documented
tolerance, and each bench needs to say *why* its tolerance is what it is.

## 5. What this does NOT decide

- **Whether 4-bit is worth it.** The L2 argument says it makes R=2 affordable
  (76% vs 152%). It does not say the accuracy holds, and nothing in this
  repository measures that yet.
- **Which FP4 variant.** `precision.py` implements MX (E8M0 shared block
  exponent) and mentions NVFP4 (FP8 block scale). They are different hardware.
- **Whether the array should instead be reshaped** (m-blocking at batch > 1),
  which needs no new numeric contract at all.

## 6. Recommended order of work, if this is picked up

1. **Decide int4-vs-FP4** (§2). Everything downstream depends on it and it is
   a one-line answer with a large blast radius.
2. **Add the accuracy chain to the model** (§3): quantise → GEMM → compare.
   This needs no RTL and answers "does 4-bit hold" before any multiplier is
   written. If it fails, the whole path is moot.
3. **Then one PE**, not the array: a single `mac_pe` variant with a bit-exact
   test against `precision.py`'s dequantised values.
4. **Only then** the mesh and the feeder, whose changes are mechanical once the
   PE is settled.

Step 2 is the cheapest and the most likely to change the plan.
