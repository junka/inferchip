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

**Section retracted — see §4a.** The count was right; the consequence was not.

| kind | count | consequence |
|---|---|---|
| RTL benches comparing exact values | 15 test modules, 9 sim targets, ~47 configurations | every bit-exact assertion becomes approximate |
| `tests/test_precision.py` | passes today | unchanged — it tests formats, not a datapath |
| `model/precision.py` | no changes needed | it is already the reference |

The RTL benches are the cost. `make sim-all` and the eleven `sim-*` targets
assert `==` against golden models; a float datapath needs a documented
tolerance, and each bench needs to say *why* its tolerance is what it is.

### 4a. Built: `rtl/fp4_pe.sv`, and the tolerance list was wrong

`make sim-fp4-pe`. The premise above — "a float datapath makes `==`
impossible" — is false for FP4, and one PE settles it.

Every e2m1 magnitude is a multiple of 0.5 (`0, .5, 1, 1.5, 2, 3, 4, 6`), so
the whole format is `D x 2^-1` for integer `D` in `[-12, 12]`. Decode to `D`,
multiply as integers (`|D1*D2| <= 144`, exact in int10), and

    (0.5*D1) * (0.5*D2) = D1*D2 / 4

is **exactly** the real product, already in the accumulator's units. There is
no rounding anywhere in the multiplier, so the five benches in
`sim/test_fp4_pe.py` assert `==` and pass:

* all 16 codes decode to `model/precision.py`'s value
* all 256 code pairs multiply exactly — the assertion this section said
  would need a tolerance
* a 32-term dot product is exactly the sum of its products
* `clear` overwrites pre-clear accumulation
* operands shift one cycle

So the other fourteen benches keep their `==`. The tolerance work this
section budgeted does not exist. What FP4 actually costs is **decode logic**,
not accuracy budget.

## 4b. The block scale is a structural constraint, not a tail

The PE deliberately does not apply the microscaling scale: one scale covers a
whole block, so it belongs at the block boundary. That is not a detail — it
constrains the accumulator, and `cycles.py:337` currently assumes the opposite.

**`cycles.py` charges `2S-1` once per tile**, on the stated ground that block
`i+1`'s fill overlaps block `i`'s drain into **one** accumulator. That overlap
exists because an int8 tile accumulates the whole `K` into one register.

With block-32 scaling over `K = 2560` there are **80 distinct scales** per
output row. Summing all 80 into one accumulator would collapse them into one,
which is **not** the arithmetic `make accuracy` measured (§3). Two ways out:

| option | cost |
|---|---|
| ~~one accumulator per block~~ | **RETRACTED — see §4e. Two accumulators suffice; this row over-counted by 40x.** |
| rescale-and-add per block | one extra multiply per block per PE = **1 per 32 MACs (3.1%)**, and a **serial** dependency in the accumulation chain |

The first option was wrong and is corrected in §4e: a PE needs **two**
accumulators, not 80. So this is no longer an either/or. The rescale path is
buildable, and the remaining question is only whether its extra multiply-add
costs cycles.

The scale itself must still be delivered with the operand, because a PE cannot
infer a block boundary it is not told about.

**Two of three questions are answered; the third is not about state.**

1. ~~One accumulator per block, or 80?~~ **Two.** §4b over-counted by 40x —
   see §4e.
2. ~~Does the accumulation order change the accuracy result materially?~~
   **No; only truncation does.** See §4d.
3. **The throughput cost is still unmeasured.** The rescale adds one
   multiply-and-add per 32 MACs. Whether that costs *cycles* depends on whether
   it pipes behind the next block's MACs, and only RTL answers that.

**If block-32 is too expensive structurally, the answer is a longer block, not
a better PE** — and §4c now answers that: it is not too expensive. RTL measures
a k-block's marginal cost as `K_BLOCK`, so there is no per-block skew to
amortise and no tension to resolve.

## 4c. Block length: the 4.49x was wrong, and RTL says so

**This section originally claimed block-32 costs 4.49x the cycles of block-256**,
by charging `K_BLOCK + 2S - 1` per k-block:

| `K_BLOCK` | blocks | cycles (as claimed) | skew overhead |
|---|---|---|---|
| 256 | 10 | 5110 | 50% |
| 32 | 80 | 22960 | **89%** |

That arithmetic was done by hand and never went through `cycles.py`, which says
the opposite at `cycles.py:337`: the fill of block `i+1` **overlaps** the drain
of block `i`, so `2S-1` is paid **per tile**, not per k-block. The claim and the
model contradicted each other and the claim was the one written into this doc.

### Measured: the marginal cost of a k-block is `K_BLOCK`, not `K_BLOCK + 2S - 1`

`sim/run_cycles_check.py` at S=8, K_BLOCK=16, varying only the number of
k-blocks:

| `N_KB` | `K` | RTL cycles |
|---|---|---|
| 3 | 48 | 64 |
| 4 | 64 | 80 |
| 6 | 96 | 112 |
| 9 | 144 | 160 |
| 12 | 192 | 208 |

Perfectly linear, slope **16.0 cycles per k-block** — exactly `K_BLOCK`. A
per-block skew would give 31. The intercept is 16, which is `2S-1 = 15` plus
the one control cycle the closed loop already charges. So the skew is exposed
**once per tile** and the k-blocks are genuinely gapless.

### The tension is therefore absent, and slightly inverted

`make cycles` at S=128, K=2560, varying `K_BLOCK`:

| shape | 32 | 64 | 128 | 256 | b32/b256 |
|---|---|---|---|---|---|
| 128x2560x128 | **2975** | 3007 | 3071 | 3199 | 0.93x |
| 128x2560x512 | **11900** | 12028 | 12284 | 12796 | 0.93x |
| 128x11008x512 | **45692** | 45820 | 46076 | 46588 | 0.98x |
| 128x16384x4096 | **537568** | 538592 | 540640 | 544736 | 0.99x |

**Block-32 is faster than block-256 at every shape tested.** Both remaining
terms are linear in the k-block count:

* `first_fill = k_blk / ways` — total `K/ways`, independent of `k_blk`
* `compute` — padded MACs / `S^2`, independent of `k_blk`

The only reason block-32 wins is that `first_fill` is charged as
`k_blk/ways` per k-block while the *number* of k-blocks rises as `1/k_blk`, so
a longer block exposes a larger first fill. It is a sub-1% effect at realistic
shapes, which is why it stayed invisible.

**So there is no 4.49x conflict to reconcile.** The two requirements do not
pull against each other: microscaling's block-32 is, if anything, the cheaper
choice, and the design is free to take it on accuracy grounds alone.

What the block length *does* decide is something §4c never asked: **how many
tiles a layer has**, and therefore how much of the fixed per-tile cost — the
`2S-1` skew and the `K_BLOCK/ways` first fill — the whole layer pays. That is a
tiling question, and §6's item 4 is where it belongs.

### 4d. The rescale costs accuracy only through truncation — `rescale_cost()`

`make accuracy` now runs it. Applying the scale per block changes the **order**
of accumulation, and that order is free: scaling each partial before adding is
the same sum as one long dot product, exact to ~1e-15. Measured on a
`K=512`, block-32 GEMV row:

| fractional bits | truncation's own error | total |
|---|---|---|
| 0 | 1.3e-01 | 23.9% |
| 2 | 3.3e-02 | 19.2% |
| 4 | 8.8e-03 | 18.8% |
| 8 | 5.4e-04 | 18.67% |
| 12 | **3.3e-05** | 18.66% |
| 16 | 2.1e-06 | 18.66% |

The 18.66% floor is the quantisation error at this shape (a 1-row GEMV; the
32-row figure in §3 is 15.62% — the difference is shape, not format).

**So the answer to question 2 is a specification, not a design problem:** the
accumulator needs **≥ 12 fractional bits**, and beyond that the rescale is free
in accuracy. At 0 bits it costs 13%, which is why this had to be measured rather
than waved through.

**What §4d does not settle** is question 3. The rescale still costs a multiply
every 32 MACs and still sits in the accumulate chain, so the *throughput* cost
of §4b stands. What is now settled is that the block scale need not cost
*accuracy* — the total is the quantisation error with or without it, provided
the accumulator is wide enough.

### 4e. Two accumulators, not 80 — §4b's state estimate was 40x too high

§4b's table said a block-scaled PE needs "one accumulator per block": 80 x 32 b
= 2560 bits, 5 MB at S=128, and therefore not buildable. That mistook *one
accumulator per scale in flight* for *one per scale in the whole row*.

A row's 80 blocks are visited **one at a time**. Only two partials are ever
live:

| accumulator | holds |
|---|---|
| `acc_blk` | the current block's unscaled code sum |
| `acc_row` | every completed block, already scaled and added |

At a block boundary both update in the same cycle, and non-blocking assignment
is what makes that one step rather than a race:

```systemverilog
acc_row <= acc_row + scale_blk * acc_blk;   // reads OLD acc_blk
acc_blk <= prod_ext;                        // first MAC of the next block
```

So the required state is 2 x 32 b = **64 bits per PE**, or **128 KB at S=128** —
§4b's figure divided by 40.

The option was never "80 accumulators or a serial rescale". It is "two
accumulators plus a multiply-add every 32 MACs", and that multiply-add is **3.1%
of the MACs**, not a redesign. §4b's table is retracted above.

**What this leaves open** is only question 3: whether the added multiply-add
costs *cycles*. `acc_row`'s add is a serial dependency at each block boundary,
but a block boundary is also where the pipeline is already refilling (`2S-1`
cycles of skew), so it may hide. That needs RTL and is the last piece of the
block-scale question.

### 4f. Built: `rtl/fp4_pe_block.sv` — zero cycles, and a depth that pipelines away

`make sim-fp4-block`. §4b's "one extra multiply per 32 MACs and a serial
dependency in the accumulate chain" is wrong on both counts, for a reason
specific to what MX actually is.

**The multiply does not exist.** MX's block scale is **E8M0 — a power of two**,
so `scale * acc_blk` is a **barrel shift**. The 3.1%-of-MACs multiply was never
a multiply.

**The cycles do not exist either.** The rescale rides the `clear_in` cycle,
which the array already spends marking a block boundary. Measured: `n_blocks x
BLOCK` MACs plus **one drain per row** — not one cycle per boundary. That drain
is the drain an int8 array already has when a tile finishes.

Two bugs the bench found, both of which produced *plausible* numbers:

* **The scale was one block late.** At a boundary `acc_blk` holds the previous
  block's sum, but the live `scale_exp` is the *next* block's exponent. The
  first version scaled every block by its successor's and returned 16.0 where
  12.0 was correct. Fixed by latching the exponent with the block, so the scale
  travels with the data rather than with the cycle — what §4b had already
  written down as a requirement, but the RTL did not do.
* **`clear_in` is not `start_in`.** It marks both "tile start" and "block
  boundary", and `acc_row` must **zero** at the first and **accumulate** at the
  second. Without the distinction the array carries the previous tile's rows
  into the next — wrong, and not visibly wrong.

**The real cost was depth, and it pipelines away.** The shift-then-saturate
chain measured **16 levels**, making the PE 49 deep — longer than a whole
layer's sequencer at 43, and marginal at 1.5 GHz (49 x 11-18 ps = 539-882 ps
against a 667 ps budget). But a boundary is **32 MAC cycles apart** and the
array refills for `2S-1 = 255` cycles after one, so nothing reads `acc_row` in
between: the rescale was never obliged to finish in one cycle.

Split into capture → shift/saturate → add (`make timing`, sky130, Yosys ltp):

| module | depth | cells |
|---|---|---|
| `mac_pe` (int8) | 36 | 675 |
| `fp4_pe` | **33** | 433 |
| `fp4_pe_block`, one cycle | 49 | 1695 |
| `fp4_pe_block`, pipelined | **34** | 1800 |

FP4's decode is **cheaper than int8's multiply** — that part of §2's impact
list was pessimism. And at 34 the block-scaled PE sits below both `array_layer`
(42) and `tile_seq` (43), so it does not touch the critical path.

**So the block scale costs: no accuracy** (>=12 fractional bits, §4d), **no
state** (two accumulators, §4e), **no cycles and no depth** (§4f), and **no
block-length penalty** (§4c, where the 4.49x it originally claimed is
retracted by RTL). The block scale is now fully costed and it is cheap on every
axis measured.

### 4g. The feeder packs nibbles, and it is free

§2 listed "nibbles pack 2 per byte, which changes the read mux" as a thing that
breaks. Measured three ways, it is not a cost — it is the cheapest win in the
4-bit project.

**Depth: identical.** A 4-bit-lane select and an 8-bit-lane select over the same
port width both measure **4 levels** (Yosys `ltp`, generic gates). Extracting a
nibble is *wiring*, not logic, so the "read mux" §2 feared does not exist.

**Capacity: halves the weight buffer.** At the design point
(`act_bits=8, weight_bits=4`, S=128, `K_BLOCK=256`, 3 buffers):

| layout | A | B | total | of 256 KB |
|---|---|---|---|---|
| one code per byte | 96 KB | 96 KB | 192 KB | 75% |
| nibble packed | 96 KB | **48 KB** | **144 KB** | **56%** |

**And it buys k-indices for free.** `tile_sram`'s load port is
`8*S*LD_WAYS` **bits**. At 4-bit payload the same wire carries **twice** the
k-indices per cycle — `LD_WAYS` doubles without widening anything. Feeding that
through `cycles.py`'s `first_fill = tiles * k_blk/ways`:

| shape | ways=1 | ways=2 | gain |
|---|---|---|---|
| 128x2560x128 | 3199 | 3071 | 4.0% |
| 128x11008x512 | 46588 | 46076 | 1.1% |
| 128x16384x4096 | 544736 | 540640 | 0.75% |

The gain is modest — `first_fill` is a small term at realistic shapes — but it
is a **free** doubling, and it stacks with §4c's finding that block-32 has no
cycle penalty: the FP4 path can have short blocks *and* a wide load port.

**The one thing to be careful about** is that the A side is int8 in the design
point, so only the **B (weight) ports** pack. A packs only if activations go to
FP8/FP4, which `precision.py` supports but the design point does not use.

### 4h. Built: `rtl/fp4_array.sv` — and the block exponent cannot be broadcast

`make sim-fp4-array`. The PE and the block boundary were both tested in
isolation, where **skew does not exist**. The mesh is where it does, and it
produces the one structural finding this 4-bit detour was worth taking.

**The skew is 254 cycles; the block is 32.** At S=128 the mesh is `2S-2 = 254`
cycles deep, which is **eight microscaling blocks**. PE(0,0) is working on block
`i+7` while PE(127,127) is still on block `i`. So the obvious implementation —
hold one block exponent "constant while it is constant" — hands most of the
array the **wrong scale**. Each exponent has to travel the mesh exactly like the
operand it belongs to: A's flows right with A, B's flows down with B, and each
PE sums the two it receives. Same skew, same arrival, no broadcast.

**The exponent mesh is wider than the data mesh.** A PE now sees 4+4 data bits
and 8+8 exponent bits — **24 against int8's 16**. FP4 halves the data and still
widens the mesh **1.5x**. At S=128 the exponent registers alone are **32 KB,
25% of the accumulator state**. §2's "18 occurrences of `[7:0]`" was the wrong
thing to count: the widths shrink, the *number of nets per edge* grows.

**Two bugs the bench found, and S=4 would not have:**

* `b_exp_v` was a **wire** while `b_v` was a **register**, so B's exponent
  arrived at PE(r,c) `r` cycles early. At S=4 the offset stayed inside one block
  and every index lined up; at S=8 PE(4,0) was scaled from the wrong `k` and
  read *exactly half* the right answer. Both exponent paths are now registers.
* The test's own exponent pattern was wrong at S=16: `E_B = c+1` asks for
  `2^17 x 4 x 2 x 2^12 = 2^32`, past int32. The DUT saturated correctly; the
  test was at fault.

**So three sizes are in the target, not one.** S=4 passes both bugs. That is a
general lesson this bench cost an hour to learn: a mesh test at the smallest
size tests the wiring, not the skew.

Also new: `fp4_pe_block` gains **`start_out`**, because `start` must travel the
same path as `clear` — it is meaningful only where the boundary it qualifies
arrives (§4f).

### 4i. The exponent channel: 3x the wire, or 3.1% of the throughput

`tile_sram` now delivers FP4 codes (`DATA_W=4`, §4j below), but nothing carries
the **block exponent** — and `fp4_array` needs one per lane per operand. That is
the last missing wire, and it pulls two ways at once:

* **as a wire it is expensive.** An 8-bit E8M0 exponent per lane per operand is
  **twice the width** of the 4-bit code it scales, so a full side-band is
  **3x the data traffic** — 128 B/step becomes 384 B/step at S=128.
* **as information it is nearly free.** An exponent is constant for 32
  consecutive reduction indices, so per k-block the exponents are **1/32** the
  size of the codes they describe.

`make fp4-scale` prices the three channels:

| channel | B/step | vs data | overhead | note |
|---|---|---|---|---|
| `wide` | 384 | 3.00x | 0.00% | codes + exponents every step |
| `shared` | 128 | 1.00x | **6.25%** | **2** exponent-only steps per block |
| `hold` | 384 | 3.00x | 0.00% | wide wires, driven at boundaries only |

**`shared` costs 6.25%, not the 3.12% this section first claimed.** A stolen
step carries `data_bytes` of payload; a block needs `exp_bytes` of exponents, so
the count is the **ratio** `exp_bits / code_bits` — which is exactly **1 at
int8** (why the idea looks free) and **2 at FP4**, because the exponent is twice
the code it scales. The first version of the model charged one step and
understated the cost by 2x.

**That inverts the naive intuition**, and it is the reason this is worth
measuring rather than reasoning about: **halving the data makes this channel
worse**, because the exponent side-band did not shrink with the codes. FP4's win
is in the codes, and this path pays for the part that did not halve.

**`hold` is not a third option**, and the model says so explicitly because it is
the one people assume is a third thing: it is `wide` with a switching saving,
not an area saving.

**Recommendation: still `shared`.** The comparison that matters is against
`wide`: 3x the operand wire **every cycle** versus 6.25% of the cycles — two
cycles out of a 32-deep block. The margin is real but thinner than first
claimed.

**Does the exponent need 8 bits? Measured: no — 3 is enough — and it is
probably not worth acting on.** `make fp4-exp`, block 32, on the same synthetic
outlier-bearing weights §3 uses:

| tensor | exponent range | span | bits |
|---|---|---|---|
| weights | [-2, 4] | 6 | **3** |
| activations | [-2, 0] | 2 | 2 |

Sensitivity to the one assumption that could break that (outlier strength):

| outlier x | 5 | 10 | 20 | 50 | 100 | 1000 |
|---|---|---|---|---|---|---|
| span | 4 | 5 | 6 | 7 | 8 | 12 |
| bits | 3 | 3 | 3 | 3 | 4 | 4 |

Even at **1000x** the span is 12, inside 4 bits. So a 4-bit exponent would halve
`shared`'s cost back to **3.12%**.

**But 8 bits is what the OCP MX spec carries.** Narrowing it is a **format**
change that puts this project off-spec for MXFP4 and breaks interop with
anything that produces standard MX blocks. A 3.12% saving is not worth that, so
the finding is worth *knowing* and not worth *acting on*.

**The weights are synthetic**, which the module states first rather than last:
every number is a statement about this distribution. What transfers is the
**rate** — roughly one bit of span per 5x of outlier strength — not the absolute
value.

### 4j. Built: `tile_sram` `DATA_W`, so the feeder speaks FP4 codes

`make sim-fp4-sram`. The storage was already word-addressed
(`WORD_W = 8*LD_WAYS`), so the element width was the only thing hard-coded:
replacing `8` with `DATA_W` makes it a parameter, and `DATA_W=8` (the default)
elaborates **bit-identically** — proven by all eight existing int8 sim targets
still passing.

**`WDEPTH` does not change with element width**, and that is the subtle part: a
word still holds `LD_WAYS` reduction indices, each just narrower. So a 4-bit
build has the same number of words at half the bytes — §4g's capacity result —
without touching any addressing.

**The bench found my own mistake twice.** `test_tile_sram_fp4` first checked row
`j` against `a_codes[j][t]`, then B column `c` against `b_codes[t][c]`. Both are
wrong: **the feeder applies the skew to both operands** (`addr = addr_idx - j`
drives `a_val` and `b_val` alike), so the array receives an already-aligned
diagonal and lane `j` carries index `gk-j`. The skew is easy to forget precisely
*because* the module applies it rather than passing it through.

### 4k. Built: `rtl/fp4_layer.sv` — and GEMV exposed four bugs GEMM could not

`make sim-fp4-layer` (GEMM) and `make sim-fp4-layer-gemv`. The whole FP4
reduction: feeder -> mesh -> drain, and in GEMV a `gemv_reduce` that sums the R
partial rows back into one.

**Both `acc_drain` and `gemv_reduce` needed ZERO changes**, for the same reason:
neither looks at a scale. One slices `W_ACC*S` bits per row, the other adds R
rows, and adding values in `2**-F_BITS` units gives a value in `2**-F_BITS`
units. That is measured, not argued — the GEMM bench asserts the drained
integers equal the exact result times `2**F_BITS`.

**GEMV is the mode the 4-bit project exists for** (§1e: R=2 doubles the array
ceiling and was affordable only once the weights halved), so it needed a real
bench — and it found **four separate bugs, every one of which returned a
plausible number rather than crashing**:

1. **`gemv_reduce` was never instantiated.** The drain was `acc_drain`
   unconditionally, so GEMV walked S rows through a one-row path.
2. **The block boundary was counted in the wrong unit.** `t_cycle` counts
   *steps*. In GEMM a step is one reduction index; in GEMV a step delivers R
   indices, so a block of `M_BLOCK` indices is `M_BLOCK/R` steps.
3. **The tail is the skew PLUS the pipeline.** The last boundary is injected at
   the array's top-left and needs `2(S-1)` cycles to reach the far PEs before
   the rescale stages run. A tail of `PIPELINE_DEPTH` alone lost the far PEs'
   last block.
4. **`done` must wait for the tail.** `array_layer` can pulse `done` when `busy`
   falls; here the accumulator is not final then, and an early `done` let the
   caller read an unwritten `acc_row` — a clean all-zero vector,
   indistinguishable from a dead datapath.

**Why GEMM caught none of them:** it reads `acc_row` after several boundaries
and never sums partial rows, so (2) and (3) are invisible and (1) and (4) are
never exercised.

R=2 and R=4 verified at S=4 and S=8. R=4 needed one more fix: at
`R_SPLIT=4, M_BLOCK=4` a step carries a whole block, `MB_LOG2` collapses to 0,
and `t_cycle[MB_LOG2-1:0]` becomes the illegal range `[-1:0]`. The boundary test
is now `(t_cycle & (MB_STEPS-1)) == 0`, which needs no special case and gives
the right semantics at every point.

## 5. What this does NOT decide

- **Whether 4-bit is worth it.** The L2 argument says it makes R=2 affordable
  (**80.8%** vs int8's 152% — `make fp4-l2`; §1e's original 76.0% counted weight
  bits only). The accuracy chain says the per-block error survives dilution
  through a residual proxy — but that proxy's key parameter (the
  update-to-stream ratio) is an assumption, not this model's number.
- **Which FP4 variant.** `precision.py` implements MX (E8M0 shared block
  exponent) and mentions NVFP4 (FP8 block scale). They are different hardware.
  Measured cost of the E8M0 scale over an exact one: **1.36x the error** — the
  price of a barrel shift instead of a scale multiplier.
- **Whether the array should instead be reshaped** (m-blocking at batch > 1),
  which needs no new numeric contract at all.
- ~~What the block scale costs (§4b)~~ — **settled, and it is cheap.** No
  accuracy cost given ≥12 fractional bits (§4d), two accumulators rather than
  80 (§4e), and neither cycles nor depth once pipelined (§4f: 34 levels, below
  `array_layer`'s 42).
- ~~What block length is right (§4c)~~ — **asked the wrong question.** There is
  no skew-vs-block-length trade: RTL measures a k-block's marginal cost as
  `K_BLOCK`, and `make cycles` shows block-32 slightly *faster* than block-256
  at every shape. Block length is an accuracy choice, free to be 32.
- **Whether the 1.5x-wider exponent mesh matters at S=128 (§4h).** The mesh now
  carries 24 bits per edge against int8's 16, and the exponent registers alone
  are 32 KB. That is a wiring cost this doc has *counted* but not yet *priced*
  — the place it would show up is `make area` and `make timing` on the real
  array, neither of which has been run for `fp4_array`.

## 6. Recommended order of work, if this is picked up

1. ~~Decide int4-vs-FP4~~ (§2) — **done, and FP4 wins.** Measured at equal
   width, 12% lower error on outlier data. So the PE must decode e2m1.
2. ~~Add the accuracy chain to the model (§3)~~ — **done**, `make accuracy`.
   Per-block and through a residual proxy; the remaining unknown is the
   update-to-stream ratio.
3. ~~Then one PE~~ — **done**, `make sim-fp4-pe`. Five benches, all `==`. The
   tolerance list §4 budgeted does not exist.
4. ~~The mesh and the feeder~~ — **done.** §4g (nibbles are free, and buy 2x
   `LD_WAYS`), §4h (`fp4_array`: the exponent must travel, not broadcast).
5. ~~Resolve the block scale (§4b)~~ — **done.** §4d (order free, ≥12 fractional
   bits), §4e (two accumulators, not 80), §4f (no cycles; pipelined depth 34),
   and §4c retracted (no block-length penalty to reconcile).
6. ~~Connect it~~ — **done.** §4g/§4j (nibble-packed `tile_sram` port, default
   `DATA_W=8` bit-identical), §4k (`fp4_layer`: feeder → mesh → drain, GEMM and
   GEMV, R=2 and R=4 reduced to one row).

**The FP4 datapath now exists end to end and is driven by a real feeder**:
`fp4_pe` → `fp4_pe_block` → `fp4_array` → `fp4_layer`, with
`make sim-fp4-layer` and `make sim-fp4-layer-gemv` as the composition checks.
`acc_drain` and `gemv_reduce` both needed zero changes, because neither looks at
a scale.

**What it is still not** is *sequenced*: `fp4_layer` runs one k-block reduction.
`tile_seq` walks a whole layer's tiles and `l2_chain` supplies them; neither
speaks to `fp4_layer` yet. That is the remaining integration, and unlike the
pe-array work it is a genuine change of shape — `tile_seq`'s tile walk assumes
the int8 accumulator contract, and §4k's four GEMV bugs are a warning about how
much a shape mismatch can hide.

Step 2 turned out not to kill the path, which was the point of doing it first:
the cost of finding out was an afternoon of numpy, and the alternative was a
multiplier and a mesh built on an unexamined assumption.
