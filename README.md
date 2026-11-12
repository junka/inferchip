# infchip

An inference accelerator for **40B-class sparse MoE LLMs and FLUX-class image
generation**, designed from scratch without purchased compute IP.

**Current state: stage 0 — the model and the spec exist and run. No RTL yet.**

```
$ make budget      # compute / bandwidth / SRAM
$ make area        # area / power / cost
$ make cycles      # cycle-level model (stage 1)
$ make cycles-check # RTL vs model: 5,375 predicted vs 5,376 measured at S=128
$ make synth      # Yosys + Sky130: MAC area is 1.9-2.6x over-modelled
$ make sim-all     # all three cocotb testbenches (stage 2)
$ make sim-vl      # Verilator C++ bench (S=8; S=128 needs a 60 GB+ host)
$ make test        # 181 tests, all green
```

## Why this repo exists

The first failure mode of a chip project is designing the wrong thing well.
Before any RTL, this repo nails down:

1. **What the chip is for** — two concrete workloads with real tensor shapes.
2. **What numbers it must hit** — derived, not guessed, from a roofline model.
3. **What "correct" means numerically** — a bit-exact golden model that every
   RTL block will be verified against.

Everything else follows from that.

## Layout

```
model/            the numeric + performance model (this is the source of truth)
  precision.py      FP16/BF16/FP8/FP6/FP4/INT8/INT4 quantisers, RNE, saturating
  kernels.py        bit-faithful GEMM golden model (INT8 exact, FP8 wide/fp32)
  workload.py       the target workloads as concrete (M,K,N) shapes
  latency.py        image/video latency vs bandwidth, TOPS and power
  streaming.py      real-time frame-rate feasibility (fps -> TOPS -> watts)
  cycles.py         cycle-level tiling model (utilisation, not a guess)
  cycles_report.py  the report: `python -m model.cycles_report`
  roofline.py       AI/bandwidth/compute analysis + SRAM sizing
  area_power.py     first-order area / power / cost model (calibrated to silicon)
  synth_area.py     Yosys-derived MAC area, checked against area_power's constant
  budget.py         the report: `python -m model.budget`
  area_power_report.py  the report: `python -m model.area_power`
tests/            locks the numeric contract (181 tests)
rtl/              systolic array (stage 2)
  mac_pe.sv         one PE: int8 x int8 -> int32, output-stationary
  sys_array.sv      S x S mesh with a clear wavefront
  tile_sram.sv      wide-load, triple-buffered gapless feeder
  array_tile.sv     feeder + array, one tile end to end
  array_layer.sv    gapless multi-k-block reduction (1.9x vs draining)
  acc_drain.sv      sequential accumulator readout, one row per cycle
sim/              RTL testbenches
  tb_array.cpp      standalone Verilator C++ bench, verified to S=128 on b3
  test_sys_array.py 8 tests, S = 2/4/8/16
  test_array_tile.py 8 tests, S = 4/8/16
  test_array_layer.py 4 tests, gapless reduction + output drain
docs/
  spec-v0.1.md      one-page spec: targets, non-goals, open decisions
  budget.md         why each number is what it is
  cost.md           area, power, cost; includes the synthesis check on MAC area
  latency.md        can image generation go faster? (bandwidth, not TOPS)
  video.md          does the design apply to video? (no -- compute-bound, 20x)
  streaming.md      30 fps real-time: 1-2 steps fit; 20 steps does not (7x over)
  cycles.md         stage 1: utilisation, and the closed model loop (RTL-confirmed)
  rtl-array.md      stage 2: the systolic array, its timing contract, verification
  rtl-feed.md       stage 2b: SRAM feeder, and why feed bandwidth binds before MACs
  rtl-dma.md        stage 2c: wide load (2Sx) + double buffering
  rtl-layer.md      stages 2e/2f: gapless multi-K reduction + output drain
  rtl-verilator.md  stage 3: Verilator setup; S=128 verified on b3
  microarch.md      the first real architecture decisions + risk register
  isa.md            (to write) frozen command encoding
```

## The finding that drives everything

| Phase | Arithmetic intensity | Bound |
|---|---|---|
| LLM decode (batch 1) | **2.0 FLOP/byte** | **bandwidth** |
| LLM prefill (4k) | 983 FLOP/byte | compute |
| DiT, per image | 787 TFLOP | compute |

Decode and prefill are **two different machines**. The chip has a GEMM array for
prefill/DiT and a bandwidth-first GEMV/MoE engine for decode. It streams weights
from LPDDR5X because no plausible SRAM holds a 19 GB model.

Minimum viable spec (from `make budget`):

| | |
|---|---|
| Dense compute | ~1.4 POPS INT8 |
| DRAM bandwidth | 180 GB/s floor; design 256 GB/s |
| On-die SRAM | 64 MB (5% of die — not the area problem) |
| Weights @ FP4 | 19.1 GB |
| Decode throughput | ≥ 50 tok/s |
| Image, 1024², 28 steps | **2.05 s** (bandwidth-bound) |
| Video, 480p/81f | **106 s** (compute-bound, needs 20x the array) |
| Video, 480p @ 30 fps | **fits at 1–2 steps** (520–1,040 TOPS, 86–136 W) |
| Video, 480p @ 30 fps, 5 steps | **marginal** at 150 W (161 W); fits at 300 W |
| Video, 480p @ 30 fps, 6 steps (300 W) | 3,119 TOPS, 744 mm², 186 W, $431 |
| Video, 480p @ 30 fps, 20 steps | **does not fit**: 10.4k TOPS, 1,034 W, 4 dies |
| **Die (N5)** | **~359 mm²** |
| **TDP / burst** | **154 W / 286 W** |
| **Silicon** | **$139/die** (conservative; synthesis says $54–73) |

## Quick start

```bash
python3 -m model.budget          # compute / bandwidth / SRAM
python3 -m model.area_power      # area / power / cost
python3 -m model.budget --json   # machine-readable
python3 -m model.area_power --sweep   # scenario tradeoff table
python3 -m pytest tests -q       # verify the numeric contract
```

Requires Python ≥ 3.10 and numpy. No other dependencies at stage 0.

## Roadmap

| Stage | Deliverable | Status |
|---|---|---|
| 0 | Spec + golden model + budget + area/power/cost + latency | **done** |
| 1 | Cycle-level microarch model | **started** (utilisation measured) |
| 1b | ISA freeze | next |
| 2 | RTL: one systolic array + SRAM + control | **array + feeder + gapless multi-K** |
| 3 | Verification vs golden model (Verilator + cocotb) | |
| 4 | FPGA prototype, measure real efficiency | |
| 5 | Sky130/GF180 shuttle — prove the flow | |
| 6 | Commercial N6/N5 shuttle | |
| 7 | Bring-up + compiler + SDK | |
| 8 | Production test, reliability, packaging | |

## The honest constraints

- **"No IP" works for the compute core, not for PHYs.** LPDDR5X and PCIe PHYs
  must be licensed. Everyone does this; it is not where your value is.
- **Open EDA cannot close N5.** The Sky130 phase is not optional — it is how you
  learn to close timing, insert DFT, and bring up silicon before spending
  millions.
- **SRAM compiler is the real gap** in an all-open flow. OpenRAM tops out around
  130 nm-class. Budget for a licensed compiler.
- **Software is half the project.** The expert scheduler and compiler are
  co-designed with the hardware from stage 1, not bolted on after tape-out.
- **Image generation is bandwidth-bound, not compute-bound.** Time is set by
  re-reading 321 GB of weights across 28 steps, not by TOPS. Cutting sampling
  steps is the biggest lever (−43% for 28→16); more TOPS returns 0%
  (`docs/latency.md`).
- **Video generation flips that polarity.** 21× the tokens, O(S²) attention:
  it is compute-bound, 106 s/clip at 480p, and 20–40× short of interactive.
  The one component worth building for both is fused tiled attention
  (`docs/video.md`).
- **Real-time 30 fps video is a step-count problem, not a silicon problem.**
  At 1–2 diffusion steps the current part (or a 1.5× array) is enough; at 3+
  steps it is 2–17× over the power budget. Whether a 1–2 step model can ship
  acceptable quality is the open question that decides the product
  (`docs/streaming.md`).
- **Resolution x steps x fps is one budget.** 14B model at 30 fps fits one die
  at 150 W for: 480p/4 steps, 576p/3 steps, 720p/1 step. 480p/5 steps is 161 W
  — marginal, 148 W at 27 fps. 10 steps is a 2-die ~300 W card
  (`docs/streaming.md` Part 3).
- **A bigger power budget buys area, not speed — and the reticle stops it.**
  Die size is MAC-driven, not power-density-driven. At 300 W the 858 mm² reticle
  binds from step 7 (480p) while 30% of the watts are unused. 300 W doubles the
  step count (4→6); it does not make 20 steps single-die
  (`docs/streaming.md` Part 4).
- **20-step streaming is out of reach at 150 W.** ~10.4k TOPS, ~1 kW, 4 dies
  minimum (reticle alone caps one die at ~3.3k TOPS). The only single-die
  path is a 6.5B model at 512×288 (128 W). Buffering does *not* rescue a
  continuous stream, because 6.9 fps of generation cannot sustain 30 fps of
  playback (`docs/streaming.md` Part 2).

## Open decisions

See `docs/spec-v0.1.md` §8. The expensive ones: process node (N6 vs N5), DRAM
width (256b vs 512b), SRAM budget (64 vs 128 MB), and FP4 block-scale convention.
