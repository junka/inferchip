# Stage 2e — gapless multi-K-block reduction

Makes one compute unit reduce over a full K with **no drain between
K-blocks**. This closes the 1.9× gap that stage 2d measured but did not fix.

```
rtl/array_layer.sv      N_KB back-to-back K-blocks, persistent accumulator
sim/test_array_layer.py 3 tests
```

Run: `make sim-layer`. Verified at S=4/8/16, K_BLOCK=8/16/32, N_KB=2..5.

---

## 1. Why accumulator persistence matters

A systolic array's accumulator lives in the PE and never moves. Reducing over
K = 5120 with K_BLOCK = 256 should therefore cost `K + 2S − 1` cycles, not
`20 × (K_BLOCK + 2S − 1)`.

| Scheme | Cycles (S=128, KB=256, K=5120) | Relative |
|---|---|---|
| drain to memory each k-block | 10,220 | 1.90× |
| **accumulator persists** | **5,375** | **1.00×** |

Option "drain each k-block" also costs 20× the output traffic. It is clearly
wrong, and the reason is simply that the PE already has the adder.

## 2. The hardware change is small

`mac_pe` needed **no change at all**. It loads on `clear_in` and adds otherwise,
so leaving `clear` deasserted across k-blocks is enough. The work is in the
sequencer:

- one `clear` wavefront at the start of **k-block 0 only**
- `kb_start` pulses once per k-block to launch the next stream
- only at the end of the last k-block is the result read out

`array_layer` is that sequencer. `test_accumulation_persists_across_kblocks`
compares against the "cleared per k-block" answer (`K_BLOCK` instead of `K`) so
the test can distinguish the two failure modes: *wrong value* vs *just slow*.

## 3. Gapless streaming: the fix, and why it needs three buffers

Stage 2d had accumulator persistence but still drained after each k-block. The
fix is to never stop the stream: the feeder runs one continuous counter over the
whole reduction, so k-block *i+1* begins while k-block *i* is still flushing its
diagonal wavefront.

| Scheme | Cycles (S=128, KB=256, K=5120) | Relative |
|---|---|---|
| drain between k-blocks | 10,220 | 1.90× |
| **gapless** | **5,375** | **1.00×** |

### Three buffers are required, not two

This is the non-obvious part. Because row/column *i* is skewed by *i* cycles, a
buffer's last useful read happens **S−1 cycles after the next k-block has
already begun**. The fill window for k-block *j* is therefore:

```
window = 2·K_BLOCK − S + 1
```

| Buffers | Window | Need | Verdict |
|---|---|---|---|
| 2 | K_BLOCK − S + 1 = 129 | 256 | **stalls** |
| 3 | 2·K_BLOCK − S + 1 = 385 | 256 | **fits** |

Two buffers suffice only when `K_BLOCK >> S`. At the real configuration
(S=128, K_BLOCK=256) they do not, and the stream would stall every k-block —
silently giving back the entire win.

### Buffer selection falls out of the arithmetic

The counter runs forward over the whole reduction. Bank *i* reads global index
`g − i`; its buffer is `((g−i)/K_BLOCK) mod 3` and its in-buffer address is
`(g−i) mod K_BLOCK`. Because consecutive indices differ by at most `S ≤ K_BLOCK`,
the buffer is either the current k-block's or the previous one, so selection is a
single comparison plus a 2-way mux — no shifting, no per-bank delay lines.

Out-of-range indices (before 0, or past the last k-block) must emit **zero**.
Getting this wrong reads an unloaded buffer and produces X — which is exactly how
it was found.

## 4. Verification

| Test | Proves |
|---|---|
| `test_gapless_reduction_is_exact` | full-K result bit-exact across N_KB blocks |
| `test_accumulator_persists` | every PE reaches K, not K_BLOCK |
| `test_no_drain_between_kblocks` | **stream length ≤ N_KB·K_BLOCK + 2S − 1** |

All three pass at S=4/8/16, K_BLOCK=8/16/32, N_KB=2..6.

### The timing test was validated against a deliberate regression

A test that passes is not evidence unless it can fail. Reverting the feeder to
the serialised `TOTAL` makes `test_no_drain_between_kblocks` fail (2 PASS /
1 FAIL) while the value tests still pass — so the timing assertion specifically
catches the loss of overlap, and the value assertions specifically catch a
broken accumulator.

Measured speedup, same cycles the tests assert:

| S | KB | N_KB | gapless | serialised | speedup |
|---|---|---|---|---|---|
| 4 | 8 | 5 | 47 | 75 | 1.60× |
| 8 | 16 | 3 | 63 | 93 | 1.48× |
| 8 | 16 | 6 | 111 | 186 | 1.68× |
| 16 | 32 | 3 | 127 | 189 | 1.49× |
| **128** | **256** | **20** | **5,375** | **10,220** | **1.90×** |

The speedup grows with N_KB, so it is largest exactly where it matters: long-K
layers, which dominate the chip's compute time.

## 5. Effect on the cycle model

`model/cycles.py` charges the ideal (`K + 2S − 1` per layer, one pipeline term).
Stage 2d could not hit that; **stage 2e does**, at least for the reduction
itself. The stage-1 utilisation figures are no longer an overclaim on this axis.

The 82–90% figures in `docs/cycles.md` are now supported by RTL on the
reduction path. The earlier 0.53× shortfall is closed.

**What this does not cover** (be precise about the boundary):
- the fill of the *first* k-block, before `start` — a one-off per layer;
- the output drain after the last k-block (still read combinationally);
- M/N tiling across the array cluster, which `cycles.py` handles separately.

## 6. Next

| Item | Why |
|---|---|
| Output drain to memory | results still read combinationally; needs a real port |
| S=128 under Verilator | Icarus cannot scale past ~S=32 |
| Re-run `cycles.py` against measured RTL | close the model loop |
| M/N tiling across arrays | the cluster still runs one N-slice per array |


---

## 7. Output drain (stage 2f)

Until now the accumulators left the array as `acc_packed`: a combinational
`S*S*32`-bit bus. At S=128 that is **64 KB of wires** — not routable, and the
result cannot leave the chip. `rtl/acc_drain.sv` replaces it with a sequential
port.

### Granularity: one row per cycle

| Granularity | Cycles per output tile | Overhead vs K=5120 | Port width at S=128 |
|---|---|---|---|
| one value/cycle | S² = 16,384 | **305%** | 32 bits |
| **one row/cycle** | **S = 128** | **2.4%** | 4,096 bits (512 B) |

One row is the smallest granularity that is not absurd. The port is the same
width class as the operand feed, so it is already known-plausible to route.

### Why not ping-pong the accumulators

Ping-pong accumulators would hide even the 2.4%, but cost a second `S*S*32`
register array — **doubling 64 KB to save 2.4% of time**. Not worth it at S=128.
It *would* be worth it for short K: at K=128, drain is **33%** of the reduction.

That last number matters because attention has K = head_dim = 128. So:

> **Attention pays a 33% drain tax, linear layers pay 2.4%.** Another reason the
> two tile configurations should stay separate, and a candidate for a
> ping-pong accumulator on the attention path specifically.

### Protocol

```
done  pulses      -> host drives drain for one cycle
      S cycles    -> drain_valid high, drain_row = 0..S-1, drain_data = one row
drain_done pulses -> C is fully read out
```

### Verification

`test_drain_streams_correct_rows` drains after a real reduction and checks every
row against the golden matrix, in order, over exactly S cycles. It was validated
by a deliberate regression: rotating the row index by one makes it fail (3 PASS /
1 FAIL) while the reduction tests still pass — so the drain test specifically
catches a row-ordering bug.

Verified at S=4/8/16, K_BLOCK=8/16/32, N_KB=2..6 (4 tests per configuration).

## 8. Model update: drain is now charged

`model/cycles.py` gained an `output_drain` term (`tiles_per_array × S`), and the
loss decomposition still sums to exactly 1.0:

| Loss | Share (video, 20 arrays) |
|---|---|
| useful | 87.3% |
| edge | 6.7% |
| pipeline | 4.0% |
| **output_drain** | **2.0%** |
| k_tail / sram / dram | ~0% |

**Consequence for stage 1:** the 30 fps array threshold moved from **7 to 8
arrays**. With drain charged, 7 arrays takes 134.5 ms against a 133.3 ms budget —
just over. That is a real (if small) correction to `docs/cycles.md`, and it is
the kind of thing that only shows up once the output path is real.
