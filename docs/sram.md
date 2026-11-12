# SRAM: capacity, area, bandwidth, shape

`docs/cost.md` said SRAM was cheap — 64 MB, 5% of the die, "not the area
problem". That claim was made from **capacity alone**. This is the audit of the
other three ways SRAM can bind. Run it with `make sram-audit`.

The short version:

| Dimension | Verdict |
|---|---|
| **Capacity** | fine — 5.25 MB local + 64 MB L2 |
| **Area** | fine, but 3.7× less safe than the model assumes |
| **Bandwidth** | **the binding resource — 10–16 TB/s aggregate** |
| **Shape** | 2 Kbit banks, 256:1 aspect — below efficient macro size |
| **Energy** | int8 fits the allowance; fp16 exceeds it at the pessimistic end |

---

## 1. Capacity is not the problem

| | |
|---|---|
| L2 | 64 MB → **18.0 mm²** (5.5% of a 327 mm² die) |
| Per-array buffers | 28 × 1.50 Mbit = **5.25 MB** |
| Banks per array | 768 (128 per buffer × 6 buffers) |
| Bits per bank | 2,048 (256 deep × 8 wide) |

5.25 MB of local buffer against 64 MB of L2 is plainly affordable. The
`tile_sram` parameterisation (S=128, K_BLOCK=256, N_BUF=3) implies 192 KB per
array — less than the 256 KB the model already budgets. Nothing here is close
to a limit.

## 2. Shape is what makes area uncertain

Skew-by-address means bank `i` reads global index `g−i`, so **every bank needs
its own address**. That forces **768 separate 2 Kbit banks per array**, each
256 deep and 8 wide — a 256:1 aspect ratio.

Efficient SRAM macros are 16–512 Kbit and roughly square. A 2 Kbit, 256:1 bank
is far below that floor, so its area is dominated by *periphery* (decoders,
sense amps, write drivers) rather than bitcells. This is exactly where the
model's single calibrated constant is weakest.

Three estimates for the same 5.25 MB:

| Assumption | µm²/bit | Area | Note |
|---|---|---|---|
| bitcell × 1.6 (L2-shaped) | 0.034 | **1.5 mm²** | what `area_power` charges |
| bitcell × 6 (small macros) | 0.126 | **5.5 mm²** | periphery-dominated; closer to real |
| flip-flop per bit | 0.667 | **29.4 mm²** | what Yosys builds today |

A 20× spread on the same capacity, and the model charges the optimistic end
everywhere. The fabric's 1.6× overhead factor leaves 103 mm² for local SRAM +
wiring + clock + whitespace, so even the small-macro column (5.5 mm²) fits —
**area is not binding, but it is 3.7× less safe than the quoted figure.**

> That the flip-flop column exists at all is worth noting: Yosys infers *no*
> memory here (`Number of memories: 0`), so today's RTL would build 44 million
> flip-flops. That is not a proposal, it is a measurement of how far the RTL is
> from a synthesizable memory.

## 3. Bandwidth is the real constraint

One array step consumes `S` activation bytes + `S` weight bytes, every cycle it
is not stalled. Across 28 arrays:

| Precision | B/cycle/array | B/cycle total | TB/s |
|---|---|---|---|
| int8 / int8 | 256 | 7,168 | **10.75** |
| fp16 act / int8 w | 384 | 10,752 | **16.13** |
| fp16 act / fp4 w | 320 | 8,960 | **13.44** |

For scale, an H100's *whole L2* is about 12 TB/s. The arrays read their local
buffers faster than a flagship GPU reads its L2. That is expected for
array-adjacent storage — it is why the hierarchy exists — but it means
**bandwidth, not bits, is what the memory subsystem has to be designed for.**

This is also what `make sram-check` now measures in RTL: the credit port that
charges `DEMAND/PORT` clocks per step. The two numbers agree by construction,
which is the point — the model and the hardware use one definition.

## 4. Energy: a real gap at fp16

The model charges SRAM as a flat **15% of compute energy** (9.9 W). That rule
ignores both how many bytes move and how wide they are. Counting reads *and*
writes (the loader fills each buffer, the array drains it) at a local-SRAM
energy of 0.03–0.08 pJ/bit:

| Precision | Power (W) |
|---|---|
| int8 / int8 | 5.2 – 13.8 |
| fp16 act / int8 w | **7.7 – 20.6** |
| fp16 act / fp4 w | 6.5 – 17.2 |

int8 straddles the 9.9 W allowance; fp16 clears it at the pessimistic end.
The honest statement is that the flat rule is **not safe for fp16 activations**
and should be derived from bytes moved rather than from compute energy — but
that needs an energy model for the memory compiler, which does not exist here.

`tests/test_sram_audit.py::test_fp16_activations_exceed_the_flat_allowance`
asserts the gap exists so it cannot be quietly forgotten. If the assertion ever
stops failing, the rule was fixed and the test should be updated, not deleted.

## 5. What is still not modelled

- **Bank-conflict rate.** The port model charges a fixed bytes-per-cycle; real
  banking has conflicts and refresh.
- **The 3:1 read mux area.** Each bank group selects between three buffers;
  that logic is inside the fabric overhead factor, unmeasured.
- **Whether a compiler can build a 2 Kbit × 8 macro at all.** Below a certain
  size a memory compiler will refuse or produce something absurd. This is the
  single largest unknown in the SRAM story and it needs a real compiler.
- **Placement.** 768 banks per array × 28 arrays is 21,504 banks on one die;
  how they tile against the MAC footprint is a physical-design question.

## 6. What this changes

Nothing about the die size or the cost model — SRAM area fits comfortably
either way. What changes is the **risk ranking**:

1. SRAM **bandwidth** (10–16 TB/s) moves to the front. It was previously
   treated as free.
2. SRAM **macro shape** is the most likely thing to force a redesign, because
   768 tiny banks is a consequence of the skew-by-address scheme — the same
   scheme that made the array fast and verifiable.
3. SRAM **energy at fp16** is under-charged by up to 2×.

If the shape turns out to be unbuildable, the fallback is to bank by
*k-block* rather than by *row*, so a bank serves several rows from one address.
That costs the zero-cost skew and would need a different feeder — a real
redesign, which is why it is worth knowing now rather than after tape-out.
