# TMA-style load acceleration: which part applies

`make tma` — `model/tma.py`, `tests/test_tma.py`.

The load path is now the binding constraint on decode: the feeder moves **one
reduction index per clock**, so loading a token's whole K costs
`sum(k × n_tiles)` cycles regardless of how fast the array runs.

NVIDIA's TMA is the obvious reference, but "TMA" bundles four distinct
properties. Only two of them apply to this design, and the more valuable one is
not the one the name suggests.

---

## 1. The load path today

| | cycles / token / array |
|---|---|
| loader (`sum k·n_tiles`) | **1,375,744** |
| compute, R=1 | 1,484,629 |
| compute, R=2 | 797,184 |

| R | sustained | bound by |
|---|---|---|
| 1 | 1,010 tok/s | compute |
| **2** | **1,090 tok/s** | **loader** |

**The R=2 split's 3.44× array gain is not reachable.** The loader caps it at
1,090 tok/s — only **8%** above R=1. That is the entire case for fixing the
load path before adding rows.

## 2. The four TMA properties

| Property | Applies? | Value here | Cost |
|---|---|---|---|
| **Wider bursts** | **yes — the binding fix** | 2× width takes R=2 from 1,090 → 1,882 tok/s | wider load port: banks + wires |
| Asynchronous copy | mostly done | triple buffering already hides fill | nothing new |
| Bulk addressing | **no** | control-path only; this design issues one `ld_k` per cycle and is not address-bound | — |
| **Multicast** | **yes — the biggest lever** | one activation slice, 28 consumers | L2/NoC broadcast path |

The two that do not apply are worth stating plainly: **async copy and bulk
descriptors buy nothing here.** The feeder already triple-buffers, and it is
bandwidth-bound rather than address-bound. A full TMA would be machinery
without a job.

## 3. A is fetched 28 times

Here is the number that reframed the question.

| | GB per token | DRAM ceiling |
|---|---|---|
| weights, true (4 bit) | 2.10 | — |
| weights, as loaded (padded to S=128 tiles) | 2.47 | — |
| A, one copy | 0.099 | — |
| **A, as loaded** | **4.93 (50×)** | — |

All 28 arrays split N, not M, so **every one of them fetches the same
activation slice**. That duplication is bigger than every other inefficiency
in the design combined:

| Configuration | DRAM GB/token | ceiling |
|---|---|---|
| today (pad + A duplicated) | 7.40 | **1,109 tok/s** |
| A once per array (still 28 copies) | 7.03 | 1,167 tok/s |
| **A multicast (one copy total)** | **2.20** | **3,732 tok/s** |

**Local reuse recovers 5%. Multicast recovers 3.4×.** The ceiling is not the
load port and it is not the array — it is A being fetched 28 times.

## 4. Recommendation, in order

1. **A-multicast from L2.** Takes the DRAM ceiling from 1,109 to 3,732 tok/s.
   Larger than every other lever combined. It is an **interconnect** change,
   so it belongs in the NoC spec — not bolted onto the feeder.
2. **Widen the load port to 2 k-indices/clock.** Lifts the per-array loader
   from 1,090 to 1,882 tok/s, which is what lets the R=2 split pay off at all.
   After multicast this becomes the next binding term.
3. **Do not build a full TMA.** See §2.

## 5. The honest framing

What this design needs is an **A-broadcast** and a **wider load port**, in that
order — not a DMA engine. NVIDIA's TMA is the right mental model for the port
width and for the multicast, but two of its four properties do not apply to a
design that already streams correctly.

And the caveat that has followed this whole analysis: none of it raises
single-stream decode past the array's own limit. R=2 at a widened port is
1,882 tok/s; multicast is what stops DRAM from capping it below that.

## 6. Where the earlier numbers went wrong

This module exists partly because the load bound was miscalculated three times
in a row, each in a different way:

| Attempt | Error | Effect |
|---|---|---|
| 1 | `sum(layer.k)`, no `n_tiles` | understated loading 1.8× |
| 2 | added A and B bytes separately | double-counted, 2× high |
| 3 | **correct**: `sum(k × n_tiles)`, A+B share a cycle | — |

The number is load-bearing for the entire R=2 decision, which is presumably why
it kept getting attention. Recording the errors is cheaper than re-deriving it
a fourth time.

## 7. The wide load port is built (2026-11-12)

`tile_sram` now takes `LD_WAYS` consecutive reduction indices per load cycle.
`array_layer` passes it through; `LD_WAYS=1` is the default and is
byte-identical to the previous port.

### Measured: fill halves, area does not move

| | fill cycles (K=96) | cells at K_BLOCK=256 | muxes | flip-flops |
|---|---|---|---|---|
| LD_WAYS=1 | 96 | 279,169 | 98,198 | 98,304 |
| **LD_WAYS=2** | **48** | **278,646** | **98,197** | **98,304** |

Results stay bit-exact at LD_WAYS = 1, 2 and 4, and the GEMV path
(`LD_WAYS=2` + `R_SPLIT=2`) passes all five of its checks.

### The first attempt cost 36%, and the second costs nothing

**Attempt 1 — byte-wide cells, `LD_WAYS` write ports.** Each stored *bit* then
has to choose between ports, which is one 2:1 mux per bit:

| | cells | muxes |
|---|---|---|
| LD_WAYS=1 | 279,166 | 98,198 |
| LD_WAYS=2 | 379,343 | 196,502 |

**+36%.** I then predicted it would amortise as the array grows, since the load
mux is O(S·LD_WAYS) and the buffer is O(S·K_BLOCK). **That prediction was
wrong** — the ratio is flat at 35% from S=8 to S=16, because the mux is per
stored bit in both cases.

**Attempt 2 — word-wide cells, one write port.** A word holds `LD_WAYS` bytes;
the byte is selected on the *read* path. On an isolated 64×8 bank that is 504
muxes against 1,016, with identical registers. In the full feeder the cost
vanishes entirely.

The general lesson: **a second write port costs a mux per bit; a wider word
costs a mux per output.** The bit array is `S·K_BLOCK` to 196,608 bits; the
read path is `S` to 128. That ratio is why one design is free and the other is
not.

### What it changes

The load ceiling goes from 1,090 to 2,181 tok/s at LD_WAYS=2 — above the
array's R=2 limit of 1,882, so decode becomes compute-bound. That is step 1 of
`docs/next-step.md`; step 2 is the A-multicast, which takes the DRAM ceiling
from 1,063 to 1,630.
