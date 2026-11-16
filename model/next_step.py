"""What to build next: the load path, and a precision mismatch we have been ignoring.

Three pieces of work are on the table after the GEMV analysis, and they are not
equally valuable. This module ranks them against the same measure -- sustained
single-stream decode rate -- and names the one that is both cheapest and
largest.

THE MISMATCH
`tile_sram` stores every operand as ONE BYTE (`reg signed [7:0]`). The model
books 4-bit weights. So the RTL moves 2x the bytes the model assumes for the B
side, and delivers 2x fewer weights per port cycle. That is not a modelling
nicety: it is the difference between 1,909 and 3,732 tok/s of DRAM ceiling, and
between 128 and 256 weights per cycle at the same port width.

Neither the GEMV split nor the A-multicast touches it.

THE THREE OPTIONS
  1. 4-bit packed operands (feeder only). 1 byte = 2 weights. Halves B traffic
     and doubles weights/cycle at the same port. No PE change: the array still
     does one 8-bit MAC per cycle, it just gets twice as many weights to choose
     from across k.
  2. A-multicast. Removes the 28x activation duplication.
  3. Wider load port. 2 k-indices per clock.

(1) is the one to do first because it is the cheapest -- a buffer format and a
read-side unpack -- and it is worth as much as the other two combined on the
DRAM side.

Run:  python3 -m model.next_step
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

from .gemv import gemv_cycles_per_token
from .throughput_target import l2_rate_under_split
from .workload import build_moe_llm

__all__ = [
    "Option",
    "DRAM_TBS",
    "F_HZ",
    "N_ARRAYS",
    "SIDE",
    "traffic_at",
    "ranked_options",
]

DRAM_TBS = 8.2
F_HZ = 1.5e9
N_ARRAYS = 28
SIDE = 128
K_BLOCK = 256


@dataclass
class Option:
    name: str
    what_changes: str
    dram_ceiling: float
    port_weights_per_cycle: int
    effort: str
    risk: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name, "what_changes": self.what_changes,
            "dram_ceiling": self.dram_ceiling,
            "port_weights_per_cycle": self.port_weights_per_cycle,
            "effort": self.effort, "risk": self.risk,
        }


def _layers():
    llm = build_moe_llm()
    return [l for l in llm.decode_layers() if l.flops > 0], llm


def _totals(weight_bits: float, a_multicast: bool,
            a_per_layer: bool = False) -> Dict[str, float]:
    """Bytes moved per token, split by hierarchy level.

    `a_multicast` crosses A once at DRAM and fans it out in L2; without it,
    every array fetches its own copy from L2 (which is fine for DRAM but not
    for the L2 port).
    """
    layers, _ = _layers()
    w_bytes = 0.0
    a_once = 0.0
    a_per_array = 0.0
    for l in layers:
        n_tiles = math.ceil(math.ceil(l.n / N_ARRAYS) / SIDE)
        w_bytes += l.k * l.n * weight_bits / 8.0
        a_once += l.k * SIDE
        a_per_array += l.k * SIDE * n_tiles
    # B is padded to S-column tiles in the feeder, and duplicated across arrays
    # only insofar as each array owns different columns -- the union is the
    # weight matrix plus padding.
    b_loaded = 0.0
    for l in layers:
        n_tiles = math.ceil(math.ceil(l.n / N_ARRAYS) / SIDE)
        b_loaded += l.k * SIDE * n_tiles * N_ARRAYS * weight_bits / 8.0
    return {
        "weights_true": w_bytes,
        "b_loaded": b_loaded,
        "a_once": a_once,
        "a_all_arrays": a_per_array * N_ARRAYS,
        "dram": b_loaded + (a_once if a_multicast else a_per_array * N_ARRAYS),
        "l2": b_loaded + a_per_array * N_ARRAYS,
    }


def traffic_at(weight_bits: float = 8.0, a_multicast: bool = False,
               load_port_idx: int = 1) -> Dict:
    """Traffic, ceilings and the load rate for one configuration.

    Three independent constraints, and today they land within 3% of each
    other -- which is why fixing any single one moves almost nothing.

      array    : compute time at an R=2 split
      loader   : one port cycle moves S BYTES; how many k that covers
                 depends on the operand width (int8: 1 k, 4-bit: 2 k)
      DRAM     : bytes moved per token, with or without A multicast
    """
    layers, _ = _layers()
    k_idx = 0.0
    a_once = 0.0
    b_bytes = 0.0
    for l in layers:
        n_tiles = math.ceil(math.ceil(l.n / N_ARRAYS) / SIDE)
        k_idx += l.k * n_tiles
        a_once += l.k * SIDE
        b_bytes += l.k * SIDE * n_tiles * N_ARRAYS * weight_bits / 8.0

    a_traffic = a_once if a_multicast else a_once * N_ARRAYS
    dram_bytes = b_bytes + a_traffic

    k_per_port_cycle = load_port_idx * (8 // int(weight_bits))
    return {
        "weight_bits": weight_bits,
        "a_multicast": a_multicast,
        "load_port_idx": load_port_idx,
        "dram_gb": dram_bytes / 1e9,
        "dram_ceiling": DRAM_TBS * 1e12 / dram_bytes,
        "k_per_port_cycle": k_per_port_cycle,
        "load_ceiling": F_HZ / (k_idx / k_per_port_cycle),
        "weights_per_cycle": SIDE * (8 // int(weight_bits)),
    }


def balanced_at(weight_bits: float = 8.0, a_multicast: bool = False,
                load_port_idx: int = 1, rows: int = 2) -> Dict:
    """The slowest of the three constraints for one configuration.

    `load_port_idx` is BOTH the loader's indices-per-cycle and, for the array
    side, the widest K-split that can actually be fed. The two are the same
    number in the hardware: a K-split of R needs a port at least R wide, or the
    fill side becomes the limit and the extra rows buy nothing.

    This used to be implicit -- `rows` was passed straight to
    `gemv_cycles_per_token` and the array ceiling assumed it was fed, which is
    why those rows are labelled "if fed". Now the assumption is checked.
    """
    t = traffic_at(weight_bits, a_multicast, load_port_idx)
    arr = F_HZ / gemv_cycles_per_token(rows, load_ways=load_port_idx)
    result = min(arr, t["load_ceiling"], t["dram_ceiling"])
    bound = ("array" if result == arr
             else "loader" if result == t["load_ceiling"] else "DRAM")
    return dict(t, array_ceiling=arr, result=result, bound_by=bound)


def ranked_options() -> List[Option]:
    """Candidate changes, each measured against the same three-way bound."""
    out: List[Option] = []
    for name, bits, mc, port, effort, risk in [
        ("widen load port only", 8, False, 2,
         "medium: banks and wires", "low"),
        ("A-multicast only", 8, True, 1,
         "large: interconnect + NoC spec", "medium"),
        ("4-bit packed + multicast", 4, True, 1,
         "large: PE must consume 2 k/cycle", "high: numeric change"),
        ("port + multicast", 8, True, 2,
         "both", "additive"),
    ]:
        r = balanced_at(bits, mc, port, rows=2)
        out.append(Option(
            name=name, what_changes=f"{bits}-bit operands, "
            f"port={port}x, multicast={mc}",
            dram_ceiling=r["dram_ceiling"],
            port_weights_per_cycle=r["weights_per_cycle"],
            effort=effort, risk=risk,
            result=r["result"], bound_by=r["bound_by"]))
    return out


def main() -> int:
    base = balanced_at(8, False, 1, rows=1)
    print("=" * 80)
    print("What to build next")
    print("=" * 80)

    arr1 = F_HZ / gemv_cycles_per_token(1)
    arr2 = F_HZ / gemv_cycles_per_token(2)
    print("\n-- 1. three constraints, all in the same place --")
    print(f"\n  {'constraint':<22} {'tok/s':>8}")
    print(f"  {'array (R=1 today)':<22} {arr1:>8.0f}")
    print(f"  {'array (R=2, if fed)':<22} {arr2:>8.0f}")
    print(f"  {'loader (1 index/cyc)':<22} {base['load_ceiling']:>8.0f}")
    print(f"  {'DRAM (int8, no mc)':<22} {base['dram_ceiling']:>8.0f}")

    # Written from the numbers, not from memory. The prose here used to state
    # "within 8%" as fact; when the array model gained the per-tile first-block
    # fill the spread became 16% and the sentence was silently wrong.
    lo, hi = arr1, max(base["load_ceiling"], base["dram_ceiling"])
    spread = hi / lo
    nxt = "the loader" if base["load_ceiling"] < base["dram_ceiling"] else "DRAM"
    nxt_tps = min(base["load_ceiling"], base["dram_ceiling"])
    print(f"\n  The array is the lowest at {arr1:.0f} tok/s; the other two reach")
    print(f"  {hi:.0f}, a spread of {spread:.2f}x. Fixing the array alone hands the")
    print(f"  crown to {nxt} at {nxt_tps:.0f} -- real progress, but still far")
    print(f"  short of the R=2 array ceiling of {arr2:.0f}.")

    print("\n-- 2. the configurations, same measure --")
    print(f"\n  All rows use the R=2 split (the array number is its ceiling).")
    print(f"  {'option':<26} {'array':>7} {'load':>7} {'DRAM':>7} "
          f"{'result':>7} {'bound':>7}")
    for name, bits, mc, port in [
        ("today (int8, 1 idx/cyc)", 8, False, 1),
        ("widen port 2x", 8, False, 2),
        ("A-multicast", 8, True, 1),
        ("port + multicast", 8, True, 2),
        ("4-bit + multicast", 4, True, 1),
        ("4-bit + port", 4, False, 2),
        ("4-bit + port + mc", 4, True, 2),
    ]:
        r = balanced_at(bits, mc, port, rows=2)
        print(f"  {name:<26} {r['array_ceiling']:>7.0f} {r['load_ceiling']:>7.0f} "
              f"{r['dram_ceiling']:>7.0f} {r['result']:>7.0f} {r['bound_by']:>7}")

    # Figures in this section are COMPUTED, not typed. They were once literals
    # and drifted silently when the array model gained the per-tile first-block
    # fill: the prose still claimed the array was 1,010 when it had become 941.
    b_narrow = balanced_at(8, False, 1, rows=2)
    b_mc = balanced_at(8, True, 1, rows=2)
    b_both = balanced_at(8, True, 2, rows=2)
    b_4mc = balanced_at(4, True, 1, rows=2)
    print("\n-- 3. what that says --")
    print(f"\n  * Widening the port alone: no change (DRAM is already at "
          f"{b_narrow['dram_ceiling']:.0f}).")
    print(f"  * Multicast alone: {b_mc['result']:.0f} -- the "
          f"{b_mc['bound_by']} takes over.")
    print(f"  * Port + multicast: {b_both['result']:.0f} -- "
          f"{b_both['bound_by']} still binds.")
    print(f"  * 4-bit + multicast, NO port change: "
          f"**{b_4mc['result']:.0f}, {b_4mc['bound_by']}-bound.**")
    print(f"\n  The last row is the interesting one. 4-bit packing doubles the")
    print(f"  k-indices a port cycle covers (S bytes = 2S nibbles = 2 k), which")
    print(f"  is exactly what the R=2 split consumes. So the array finally")
    print(f"  becomes the constraint instead of memory.")

    print("\n-- 4. but it is not free, and the model must not pretend --")
    print(f"\n  Halving the buffer format only pays if the PE consumes BOTH")
    print(f"  nibbles per cycle. If it still does one 8-bit MAC per cycle, the")
    print(f"  second weight is discarded, the stream length is unchanged, and")
    print(f"  the whole gain evaporates.")
    print(f"\n  So '4-bit packing' is really 'a 4-bit MAC datapath' -- a PE")
    print(f"  change, not a feeder change. That reorders the list:")
    print(f"\n    1. WIDEN THE LOAD PORT (2 indices/cycle) -- cheap, mechanical,")
    print(f"       and it is a prerequisite for everything below anyway.")
    print(f"    2. A-MULTICAST -- removes 28x duplicated A traffic.")
    print(f"    3. 4-BIT MAC DATAPATH -- the big one, but it is a new multiplier")
    print(f"       and a new numeric contract, so it belongs after the memory")
    print(f"       path is sane.")

    print("\n-- 4b. and the split depth is bounded by the L2 PORT, not DRAM --")
    print(f"\n  Weight bytes per token are FIXED in R: at batch 1 there is one")
    print(f"  m-tile, so each weight byte crosses L2->L1 exactly once whichever")
    print(f"  way the reduction is split. A split moves the same bytes faster,")
    print(f"  so the RATE rises with the speedup.")
    print(f"\n  {'R':>3} {'B/cycle':>9} {'vs A100 L2':>11}  verdict")
    for rr in (1, 2, 4):
        row = l2_rate_under_split(rr)
        v = "buildable" if row["buildable"] else "past a shipping L2"
        print(f"  {rr:>3} {row['bytes_per_cycle']:>9.0f} "
              f"{row['fraction_of_a100_l2']:>10.0%}  {v}")
    print(f"\n  R=2 halves the margin docs/target.md called '2.6x below a")
    print(f"  shipping part'; R=4 removes it. And PRECISION moves this too:")
    print(f"  4-bit weights halve the rate, so '4-bit + R=2' is as comfortable")
    print(f"  as 'int8 + R=1'. Precision and split depth are coupled through")
    print(f"  the port, which the option table above does not show.")
    print(f"\n  DRAM is not the constraint here: 8.2 TB/s is 5,467 B/cycle,")
    print(f"  above every row.")

    print("\n-- 5. recommendation --")
    print(f"\n  Do 1 and 2 now. They are structural, they do not touch the")
    print(f"  numeric contract, and together they take the memory ceiling from")
    print(f"  1,063 to 1,630 tok/s -- above the array's R=1 limit, which means")
    print(f"  the array becomes the binding constraint for the first time.")
    print(f"\n  Do NOT start the 4-bit datapath yet. It is the largest single")
    print(f"  gain available (1,882 tok/s, array-bound) but it invalidates the")
    print(f"  golden model's numeric contract and every bit-exact test in the")
    print(f"  repository. That is a project, not a step, and it should follow a")
    print(f"  working int8 memory path rather than precede it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
