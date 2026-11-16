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

### Decided by measurement: FP4, not int4

`make accuracy` now runs both grids, so this is no longer an argument.
At equal 4-bit storage, block 32, on outlier-bearing weights:

| format | rel err | why |
|---|---|---|
| int4 symmetric (uniform over [-7,7]) | 1.78e-01 | one step for every magnitude |
| FP4 e2m1 ([0,.5,1,1.5,2,3,4,6]) | **1.56e-01** | dense near zero, sparse at top |

FP4 is **12% lower**. With outlier-bearing weights most values are small, so
the dense end of e2m1 spends its codes where the mass is. The margin is modest,
not the 2x a mantissa-count argument suggests — int4's linear grid is a decent
approximation, it just cannot spend codes unevenly.

This is **data-dependent**: on data whose values sit near the block maximum,
int4's uniformity would win. The ranking is measured, not general.

Two consequences for the datapath:

- `model/precision.py` is **the contract**, not a parallel universe. Candidate
  (1) — int4 × int4 → int32 — is out on accuracy, so the multiplier really does
  have to decode e2m1, and the PE is the costly variant.
- The mixed shape (int4 weights + int8 activations) is **not** a compromise:
  at 6 bits it lands within 3% of all-FP4 at 4 bits. Two extra bits buy
  essentially nothing because the weights are the binding term.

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

### Built: `model/accuracy.py`, `make accuracy`

The chain now exists. Per-layer, on outlier-bearing weights:

| scheme | bits | rel err | cosine |
|---|---|---|---|
| FP8 e4m3, block 32 | 8.0 | 2.69e-02 | 0.99964 |
| **FP8 act + FP4 w (design point)** | 6.0 | **1.17e-01** | 0.99317 |
| both FP4, block 32 | 4.0 | 1.56e-01 | 0.98778 |
| both FP4, block 16 | 4.0 | 1.27e-01 | 0.99196 |
| both FP4, per-channel | 4.0 | 3.38e-01 | 0.94467 |
| both FP4, MXFP4 (E8M0) | 4.0 | 2.12e-01 | 0.97758 |

Two results are properties of block scaling, not of the formats: the E8M0
shared exponent costs 1.36x an exact block scale, and per-channel is 2.2x
**worse** than block 32 on outliers (which is why microscaling replaced it).

### The stack: 1.17% per block becomes a few percent at the output

`layer_propagation()` pushes the per-block error through a residual stack.
For 48 blocks at 1.17% per block:

| update scale | output error |
|---|---|
| 0.05 | 0.40% |
| 0.20 | 1.59% |
| **0.50** | **3.48%** |
| 1.00 | 5.84% |

Both naive bounds are wrong. Independent errors would give `sqrt(48) x 1.17%
= 8.1%`; coherent ones would give `48 x 1.17% = 56%`. The measurement sits
**below both**, because most of the residual stream is the identity path and
no GEMM quantises it.

**The assumption this rests on** is the update scale — how large a block's
contribution is against the stream. That is exactly what residual scaling in
trained transformers is for, but it is an assumption about the model, not a
measurement of it. At 4.2B active parameters and 48 layers the real figure is
unknowable without running the model.

The practical reading: FP4's per-block error does not obviously destroy the
residual stream, so the path is worth continuing — but the surviving question
is the update scale, and that is empirical.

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
  (76% vs 152%). The accuracy chain now says the per-block error survives
  dilution through a residual proxy — but that proxy's key parameter (the
  update-to-stream ratio) is an assumption, not this model's number.
- **Which FP4 variant.** `precision.py` implements MX (E8M0 shared block
  exponent) and mentions NVFP4 (FP8 block scale). They are different hardware.
  Measured cost of the E8M0 scale over an exact one: **1.36x the error** — the
  price of a barrel shift instead of a scale multiplier.
- **Whether the array should instead be reshaped** (m-blocking at batch > 1),
  which needs no new numeric contract at all.

## 6. Recommended order of work, if this is picked up

1. ~~Decide int4-vs-FP4~~ (§2) — **done, and FP4 wins.** Measured at equal
   width, 12% lower error on outlier data. So the PE must decode e2m1.
2. ~~Add the accuracy chain to the model (§3)~~ — **done**, `make accuracy`.
   Per-block and through a residual proxy; the remaining unknown is the
   update-to-stream ratio.
3. **Then one PE**, not the array: a single `mac_pe` variant with a bit-exact
   test against `precision.py`'s dequantised values.
4. **Only then** the mesh and the feeder, whose changes are mechanical once the
   PE is settled.

Step 2 turned out not to kill the path, which was the point of doing it first:
the cost of finding out was an afternoon of numpy, and the alternative was a
multiplier and a mesh built on an unexamined assumption.
