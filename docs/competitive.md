# Position against B300 (Blackwell Ultra)

`make compete` — `model/competitive.py`, `tests/test_competitive.py`.

**Question:** can this design differentiate from, or approach, the current state
of the art?

**Short answer:** on the memory interface as currently specced (LPDDR5X
512 GB/s), **differentiate on cost**. With HBM at the same 128 GB,
**approach on bandwidth**. The gap is a memory-interface choice, not a
property of the design — and the first version of this analysis missed that.

Reference: B300, 7000 TFLOPS FP8 dense, 288 GB HBM3e, 8 TB/s, ~1400 W TDP.

---

## 1. The headline numbers

| | Ours | B300 | Ratio |
|---|---|---|---|
| Compute | 1,372 TOPS INT8 | 7,000 TFLOPS FP8 | 5.1× |
| **Bandwidth** | **512 GB/s** | **8 TB/s** | **15.6×** |
| Capacity | 128 GB | 288 GB | 2.2× |
| TDP | 173 W | 1,400 W | 8.1× |

Bandwidth is the widest gap, and decode is bandwidth-bound. That alignment is
the whole story.

## 2. Same model, both parts

The only fair comparison fixes the model and lets the hardware decide. Any
other framing lets each side pick a workload that flatters it.

| Model | Ours | B300 | Gap |
|---|---|---|---|
| 38B MoE (4.2B active) | 243 tok/s | 3,800 tok/s | 15.6× |
| 200B MoE (20B active) | 51 tok/s | 800 tok/s | 15.6× |
| 700B MoE (40B active) | 26 tok/s | 400 tok/s | 15.6× |

**The gap is constant across model sizes and equals the bandwidth ratio.**
Decode reads the active weights and nothing else, so compute does not enter.
This is worth internalising: the deficit is a fixed property of the memory
interface. No model choice hides it, and no amount of array area fixes it.

## 3. Where we actually win: cost

| | tok/s | Card $ | $/tok/s | tok/s/W |
|---|---|---|---|---|
| Ours (LPDDR5X) | 243 | ~$660 | **$2.71** | 1.4 |
| B300 | 3,800 | ~$30,000 | $7.90 | **2.7** |

**2.9× cheaper per unit of decode throughput.** Not a rounding error — it is
the business case. Most of B300's cost is DRAM: 288 GB of HBM3e at $60–90/GB
is $17,000–26,000, or 58–86% of the card. 128 GB of LPDDR5X at $3–5/GB is
$384–640.

> **Honest caveat, and it is not in our favour:** B300 is **1.9× more
> efficient per watt** despite 8× the TDP. Being cheaper per token and being
> more efficient per watt are different claims, and this design loses the
> second one. The comparison above uses silicon + DRAM only, without package,
> board, or test, so it also flatters us on cost.

## 4. The thing this analysis first missed

I compared LPDDR5X at 512 GB/s against 8 TB/s and concluded "15.6× behind,
differentiate on cost". That conclusion was built on a constraint that **does
not apply at 128 GB**.

**128 GB of HBM3e is six stacks.**

| | |
|---|---|
| Stacks | 6 × 24 GB = 144 GB |
| Bandwidth | **7.2 TB/s** (vs 512 GB/s LPDDR) |
| Interposer | 6 stacks flanking the die: 62–84 mm wide, ~1.6–1.8 reticles of area |
| Package | **2-reticle-column CoWoS-class** — H100/B200 territory, not a standard BGA |
| DRAM cost | ~$9,600 (vs ~$512 LPDDR) |

> The first version of this table said "~1.2 reticles, within what B200-class
> parts already build." The area figure was roughly right and the conclusion
> was wrong: width, not area, is the constraint, and 62 mm across a 26 mm
> reticle needs stitching. See `docs/soc-hbm.md` for the corrected floorplan.

During the 1 TB study I concluded HBM was "a different product class" because
it needed 43 stacks and six reticles of interposer. **True at 1 TB, false at
128 GB.** The 1 TB analysis scared me off a technology that is entirely
ordinary at the capacity we actually chose.

### What HBM changes

| | LPDDR5X 512 GB/s | HBM3e 128 GB |
|---|---|---|
| Bandwidth | 0.5 TB/s | **7.2 TB/s** |
| 38B MoE decode | 243 tok/s | **3,420 tok/s** (90% of B300) |
| DRAM cost | ~$512 | ~$9,600 |

The decode gap nearly closes. What does not close is **compute**: at 7.2 TB/s
the arrays become the limit for prefill and image generation, where the 5.1×
TOPS gap bites.

## 5. Differentiate or approach?

**With LPDDR5X as specced: DIFFERENTIATE on cost.**
~2.9× cheaper per tok/s, 173 W vs 1,400 W, at 1/5 the compute. A credible
product for cost- or power-constrained deployment where a $30k card is
overkill. The 243 tok/s single-stream figure clears the 200 target.

**With HBM3e at 128 GB: APPROACH.**
3,420 tok/s on a 38B MoE, 90% of B300's bandwidth, at roughly a quarter of the
price. The remaining gap, and it is a real one, is compute for prefill and
image work.

## 6. What this means for the decisions on the table

The memory choice is now a fork with a clear shape:

| Option | Decode | DRAM $ | Reticles | Verdict |
|---|---|---|---|---|
| LPDDR5X 512 GB/s | 243 tok/s | ~$512 | 1 (no interposer) | cost play |
| HBM3e 6 stacks | 3,420 tok/s | ~$9,600 | ~1.2 | performance play |

Both are real parts at 128 GB. The difference is **$9,000 of DRAM for 14× the
decode rate** — which at $/tok/s is roughly a wash ($2.71 vs ~$2.9 including
silicon), and at absolute performance is not close.

**So the question is no longer "can we compete on speed" — it is "which market
are we selling into":**

- **Cost-sensitive edge/embedded inference.** LPDDR5X, 173 W, a fraction of the
  price. Differentiate on $/tok/s and watts.
- **Performance inference.** HBM3e, 3,400 tok/s. Approach on decode, accept a
  compute deficit on prefill.

What the design cannot do at either point is beat B300 on absolute compute. The
1,372 TOPS was sized for image generation, not for competing with a 7000-TFLOPS
FP8 part.

## 7. Caveats

- B300 figures are public specs; real sustained numbers are lower and
  workload-dependent.
- Pricing is 2026 street, not cost. HBM3e allocation is tight and that
  matters more than the $/GB.
- Our $660 is silicon + DRAM only. A real card adds package, board, power
  delivery, test — likely 2–3× for a single part.
- HBM requires an interposer and a 2.5D package flow this project does not
  have today. It is a real option, not a drop-in.
- Nothing here addresses software: B300 has CUDA and a decade of kernels. A
  new part with no compiler has zero usable performance regardless of these
  numbers.
