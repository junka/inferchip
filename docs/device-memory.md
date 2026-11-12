# Device memory: can it scale to 1 TB?

`make devmem` — `model/device_memory.py`, `tests/test_device_memory.py`.

**Not as a parameter change, no.** DRAM capacity is sold attached to channels,
and channels are sold attached to pins on the die. Scaling 24 GB → 1 TB is a
42× capacity jump that costs 32× the channels unless the memory *type* changes.

The answer has three parts: what needs the capacity, what it costs to build it,
and what you would actually be building.

---

## 1. What needs 1 TB?

| Workload | GB | of 1 TB |
|---|---|---|
| **This part: LLM + DiT** | **27.3** | **2.7%** |
| same, at 8 bit | 54.6 | 5.3% |
| a 1T-parameter model at 4 bit | 500 | 48.8% |
| a 1T-parameter model at 8 bit | 1000 | 97.7% |

This part needs 27.3 GB. 1 TB is for a *different product with a different model
on it*. That has to be said first, because otherwise the rest of the analysis
looks like engineering a feature nobody asked for.

## 2. Keeping LPDDR5X: capacity is sold with channels

A JEDEC 64-bit LPDDR5X channel tops out at 32 GB (2 ranks of 16 Gbit dies), so
beyond 32 GB capacity forces channels one at a time — **32 GB per 64 pins, and
pins are die area.**

Channels are needed for capacity **or** bandwidth, whichever is larger:

- capacity needs `ceil(capacity / 32 GB)` channels
- bandwidth needs `ceil(GB/s / 68.27)` channels

The current part is **bandwidth-driven**: 24 GB would fit in one channel, but
256 GB/s needs four.

| Capacity | Channels | Pins | PHY mm² | % die | Driven by |
|---|---|---|---|---|---|
| **24 GB (current)** | 4 | 256 | 11.2 | 3% | bandwidth |
| 64 GB | 4 | 256 | 11.2 | 3% | bandwidth |
| 128 GB | 4 | 256 | 11.2 | 3% | bandwidth |
| 256 GB | 8 | 512 | 22.4 | 7% | capacity |
| 512 GB | 16 | 1,024 | 44.8 | 14% | capacity |
| **1,024 GB** | **32** | **2,048** | **89.6** | **27%** | capacity |

At 1 TB the **PHY alone is 90 mm² — over a quarter of the die** — driving 2,048
pins, to deliver 1.1 TB/s of bandwidth the compute path never asks for (peak
demand is 171 B/cycle = 256 GB/s).

> Note the first row is the sanity check: it reproduces the real 4-channel,
> 256-pin part. If that row were wrong, the whole table would be.

## 3. Switching to HBM: the pin problem becomes a space problem

HBM fixes the pin issue — a stack is one wide, short link — and replaces it with
a keep-out issue. Each HBM3e stack (24 GB) eats ~121 mm² of interposer, and a
reticle is 858 mm².

| Capacity | Stacks | Bandwidth | Verdict |
|---|---|---|---|
| 24 GB | 1 | 1.2 TB/s | fits one interposer |
| 96 GB | 4 | 4.8 TB/s | 2 reticles |
| 192 GB | 8 | 9.6 TB/s | ~3 reticles |
| 384 GB | 16 | 19.2 TB/s | multi-reticle |
| 1,024 GB | **43** | **51.6 TB/s** | **~6 reticles of interposer** |

Real parts calibrate this: B200 puts 2 dies + 8 HBM3e on roughly 3 reticles of
interposer. 1 TB needs 43 stacks — a different product class, not a bigger
package.

## 4. The practical ceiling

| | |
|---|---|
| One package, any memory type | **~192 GB** |
| On-package LPDDR (soldered) | 64–128 GB |
| 1 TB | a board with 100+ packages, or a rack |

## 5. What 1 TB would and would not buy

**It would not buy inference speed.** Speed is bandwidth, and bandwidth is
pinned by pins. The hierarchy reads 27.3 GB of weights; the other 99% would sit
idle during inference.

**It would buy:**

- serving many models from one device (model swap stops costing a reload)
- 1M+ token context, where KV cache alone is hundreds of GB
- batch inference with per-request working sets

All three are **server products** with a different DRAM budget, a different
power envelope, and a different price. If that is the target, it should be
designed as such from the start — not by stretching this design.

## 6. Recommendation

Keep **32 GB** (see D8 in `docs/spec-v0.1.md` §8, which already fixes the
3.3 GB shortfall), and revisit only if the product becomes a server.

Between 32 GB and ~192 GB the marginal cost is small and the PHY stays under 5%
of the die. Beyond that you are not choosing a DRAM size, you are choosing a
different machine.

> **The one thing that would change this:** if a future model actually needs
> the capacity. A 1T-parameter model at 8 bit is 1 TB, and running one is a
> server-scale workload. That is a legitimate target — just a different one,
> and it should be a deliberate decision made before the DRAM interface and
> package are frozen, not a parameter flipped afterwards.
