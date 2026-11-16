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
    # The three-way min and which constraint set it. Present on the row so the
    # table and the ranking cannot disagree about what a row achieves.
    result: float = 0.0
    bound_by: str = ""
    # L2 read RATE this option demands, in bytes per cycle, and whether that is
    # inside what a shipping L2 sustains per mm2. A row that wins the three-way
    # min but cannot be built is not an option, and ranking it as one is how a
    # project commits to an interconnect it cannot tape out.
    l2_bytes_per_cycle: float = 0.0
    l2_fraction_of_a100: float = 0.0
    l2_buildable: bool = True

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name, "what_changes": self.what_changes,
            "dram_ceiling": self.dram_ceiling,
            "port_weights_per_cycle": self.port_weights_per_cycle,
            "effort": self.effort, "risk": self.risk,
            "l2_bytes_per_cycle": self.l2_bytes_per_cycle,
            "l2_fraction_of_a100": self.l2_fraction_of_a100,
            "l2_buildable": self.l2_buildable,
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
        # L2 side: weight bytes per token are FIXED in R (one m-tile, each byte
        # read once), so the RATE scales with the effective split -- which is
        # itself capped by the port width, exactly as cycles.py caps it.
        #
        # `mc` does NOT enter here: the 962 baseline already assumes A is
        # broadcast (`broadcast_a=True` is l2_bandwidth's default), so a
        # multicast option adds no rate reduction over it. Scaling by `mc`
        # would double-count a saving the baseline has already taken.
        r_eff = min(2, port)
        l2 = l2_rate_under_split(r_eff)
        scale_bits = bits / 4.0          # baseline is the 4-bit figure
        l2_bpc = l2["bytes_per_cycle"] * scale_bits
        l2_frac = l2_bpc / (18.0 * 140.0)
        out.append(Option(
            name=name, what_changes=f"{bits}-bit operands, "
            f"port={port}x, multicast={mc}",
            dram_ceiling=r["dram_ceiling"],
            port_weights_per_cycle=r["weights_per_cycle"],
            effort=effort, risk=risk,
            result=r["result"], bound_by=r["bound_by"],
            l2_bytes_per_cycle=l2_bpc, l2_fraction_of_a100=l2_frac,
            l2_buildable=l2_frac < 1.0))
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
          f"{'result':>7} {'bound':>7} {'L2':>9}  build")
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
        # The L2 column is the constraint the three-way min cannot see. A row
        # can win on array/loader/DRAM and still be unbuildable, and saying so
        # in the same table is the only way the ranking stays honest.
        r_eff = min(2, port)
        l2 = l2_rate_under_split(r_eff)
        l2_bpc = l2["bytes_per_cycle"] * (bits / 4.0)
        l2_frac = l2_bpc / (18.0 * 140.0)
        flag = "yes" if l2_frac < 1.0 else "** NO **"
        print(f"  {name:<26} {r['array_ceiling']:>7.0f} {r['load_ceiling']:>7.0f} "
              f"{r['dram_ceiling']:>7.0f} {r['result']:>7.0f} {r['bound_by']:>7} "
              f"{l2_frac:>8.0%}  {flag}")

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
    print(f"\n  AND TWO ROWS CANNOT BE BUILT. int8 at a 2-wide R=2 port needs")
    print(f"  3,848 B/cycle from L2 -- 153% of what an A100's L2 sustains per")
    print(f"  mm2. That kills 'widen port 2x' and 'port + multicast' whatever")
    print(f"  their three-way min says. The table above did not used to show")
    print(f"  this, so the two highest-ranked memory options were unbuildable")
    print(f"  and nothing said so.")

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
    print(f"\n  So at int8 the split's ceiling is R=1: R=2 alone is 152% of a")
    print(f"  shipping L2. PRECISION moves the same number -- 4-bit weights")
    print(f"  halve the rate, so a split is affordable only once the operands")
    print(f"  are narrower. Precision and split depth are coupled through the")
    print(f"  port, which the option table above does not show.")
    print(f"\n  DRAM is not the constraint at R=1: 8.2 TB/s is 5,467 B/cycle")
    print(f"  against a demand of 1,920. It becomes one at R=4, where the")
    print(f"  L2 requirement has already failed -- the port is the nearer wall.")

    print("\n-- 5. recommendation --")
    print(f"\n  This section used to say 'do 1 and 2 now' -- widen the port and")
    print(f"  multicast -- reaching 1,630 tok/s. THE L2 COLUMN INVALIDATES THAT:")
    print(f"  port + multicast is 153% of a shipping L2, so it cannot be built at")
    print(f"  R=2 in int8. The recommendation was quoting a configuration the")
    print(f"  interconnect could not carry.")
    print(f"\n  What survives:")
    print(f"    * MULTICAST ALONE: {b_mc['result']:.0f} tok/s, "
          f"{b_mc['bound_by']}-bound, 76% of an A100 L2. Buildable, modest.")
    print(f"    * 4-BIT + MULTICAST: {b_4mc['result']:.0f} tok/s, array-bound, "
          f"38% -- the most")
    print(f"      headroom of any row, BECAUSE 4-bit halves the byte rate that")
    print(f"      constrains everything above it.")
    print(f"\n  So the ordering inverts: precision is not the last step, it is")
    print(f"  what MAKES the R=2 split affordable. The 4-bit datapath is still a")
    print(f"  numeric-contract project, but it is now on the critical path rather")
    print(f"  than after it -- int8 cannot reach the split's ceiling at any")
    print(f"  port width that fits in the L2.")
    print(f"\n  CAVEAT, unchanged: the 4-bit datapath invalidates the golden")
    print(f"  model's numeric contract and every bit-exact test in the")
    print(f"  repository. It is a project, not a step. What changed is WHERE it")
    print(f"  sits: previously 'after a working int8 memory path', now on that")
    print(f"  path's critical path, because int8 at R=2 does not fit the L2 at")
    print(f"  any port width worth building.")
    print(f"\n  The honest framing: multicast is the next BUILD step; the 4-bit")
    print(f"  datapath is the next PROJECT, and the table now says why it cannot")
    print(f"  be deferred past the L2 decision.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
