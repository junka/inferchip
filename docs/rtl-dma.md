# Stage 2c — wide load and double buffering

Closes the 128× feed gap that stage 2b measured. Two changes to `tile_sram`,
both cheap, neither needing new memory.

Run: `make sim-tile`. Verified at S=4/8/16, K_BLOCK=8/16/32/64 (8 tests).

---

## 1. Wide load: 2S× fewer fill cycles

The byte-wide port took **2·S·K** cycles to fill a tile. But look at the access
pattern: at reduction index *k* the array needs `A[0..S-1][k]` (a **column** of A)
and `B[k][0..S-1]` (a **row** of B). Both are exactly one byte per bank.

So one cycle can write **every bank at address k**. Fill cost becomes **K
cycles**:

| S | K | byte-wide | wide | speedup |
|---|---|---|---|---|
| 8 | 16 | 256 | 16 | 16× |
| 16 | 64 | 2,048 | 64 | 32× |
| 128 | 256 | 65,536 | 256 | **256×** |
| 128 | 512 | 131,072 | 512 | 256× |

**Speedup is 2S×**, not S×: the old port moved one byte per cycle from 2S·K
bytes, the new one moves 2S bytes per cycle for K cycles.

No extra hardware. The same 2S banks, driven wider. The win comes entirely from
recognising that a reduction index touches all banks.

## 2. Double buffering: fill becomes free

Fill (K cycles) is always shorter than streaming (K + 2S − 1 cycles), so with two
buffers the host can fill tile *i+1* while the array streams tile *i*:

```
stream period = K + 2S - 1
fill period   = K                 < stream period  ⟹  always hidden
```

The steady-state tile period is therefore **K + 2S − 1** — exactly what
`model/cycles.py` charges. The model's assumption is now an achieved property of
the RTL, not an aspiration.

`test_fill_fits_inside_stream_window` asserts the precondition
(`K < K + 2S − 1`); `test_pipelined_tiles_overlap_fill_and_stream` runs three
tiles back to back and asserts the total stays below the un-overlapped cost.

## 3. Two bugs found (both real, both instructive)

### Bug 1 — Icarus crashes on 2-D unpacked arrays

`reg [7:0] mem [0:1][0:DEPTH-1]` core-dumped the compiler. Replaced with two flat
arrays (`a_mem0`, `a_mem1`), which also map more directly onto two physical SRAM
macros. Not a modelling issue — purely a tool limitation worth recording.

### Bug 2 — inverted buffer-select made double buffering silently useless

The load path wrote `if (~cur) → mem0`, while the read path selected `cur ? mem1
: mem0`. With `cur = 0` (reading mem0) the loader wrote **mem0** — the buffer
being streamed. Results were wrong (`PE(0,1): got −856, want 687`), and
critically, *single-tile tests still passed*: the corruption only shows up in
pipelined operation, because a solo tile is loaded before streaming starts.

The fix has two parts:

```systemverilog
// loader always writes the buffer NOT being streamed
if (ld_en) begin
    if (cur) begin a_mem0[...] <= ...; end   // cur=1 reads mem1 -> fill mem0
    else      begin a_mem1[...] <= ...; end
end

// and start must adopt the buffer just filled
if (start) begin
    t_cycle <= 0;
    running <= 1'b1;
    cur     <= ~cur;    // adopt ld_buf, hand the other one back
end
```

**Lesson: a double-buffered design needs a pipelined test.** Verification that
only ever runs one tile cannot see a ping-pong pointer bug. Every subsequent
buffer-management change should be checked against
`test_pipelined_tiles_overlap_fill_and_stream`.

## 4. What is still irreducible

The **read-port** requirement has not changed and cannot:

| S | Read bandwidth during compute |
|---|---|
| 8 | 16 B/cycle |
| 128 | **256 B/cycle** |

That is `2·S` bytes/cycle (S A-values + S B-values), which is what forces the
banking in the first place. Wide loading fixes *refill*; it does not touch the
sustained read bandwidth, which is the real chip-level constraint from
`docs/rtl-feed.md` (20 arrays → ~5 KB/cycle → ~7.7 TB/s from L2).

So the SRAM story is now cleanly split:

| Concern | Status |
|---|---|
| Refill / DMA bandwidth | **solved** (2S× via wide load, then hidden by ping-pong) |
| Sustained read ports | **open** — the irreducible 2·S B/cycle per array |
| L2 aggregate bandwidth | **open** — 5 KB/cycle for 20 arrays, not yet costed |

## 5. Next

| Item | Why |
|---|---|
| Multi-K-block accumulation | one tile is still one K-block |
| Output drain to memory | results read combinationally today |
| S = 128 under Verilator | Icarus is ~60k ns/s and cannot scale |
| Re-cost L2 bandwidth in `area_power.py` | 5 KB/cycle is not in the model |
