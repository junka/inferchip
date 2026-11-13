# What to build next

`make next` — `model/next_step.py`, `tests/test_next_step.py`.

## 1. The design is balanced, which is why nothing moves

| Constraint | tok/s |
|---|---|
| array, R=1 today | **1,010** |
| array, R=2 if fed | 1,882 |
| loader, 1 index/clock | 1,090 |
| DRAM, int8, no multicast | 1,063 |

**Three of these land within 8% of each other.** That is the whole problem: fix
any one and the crown simply passes to another. Widening the load port changes
nothing because DRAM is already at 1,063. Removing the A duplication changes
almost nothing because the loader then takes over.

They have to move together, in a deliberate order.

## 2. The configurations, same measure

All rows use the R=2 split; the `array` column is its ceiling.

| Option | array | load | DRAM | **result** | bound by |
|---|---|---|---|---|---|
| today (int8, 1 idx/cyc) | 1,882 | 1,090 | 1,063 | **1,063** | DRAM |
| widen port 2× | 1,882 | 2,181 | 1,063 | **1,063** | DRAM |
| A-multicast | 1,882 | 1,090 | 1,630 | **1,090** | loader |
| **port + multicast** | 1,882 | 2,181 | 1,630 | **1,630** | DRAM |
| **4-bit + multicast** | 1,882 | 2,181 | 3,197 | **1,882** | **array** |
| 4-bit + port | 1,882 | 4,361 | 1,562 | **1,562** | DRAM |

**The last two rows are the interesting ones**, and the reason is mechanical:
4-bit packing doubles the k-indices one port cycle covers (S bytes = 2S
nibbles = **2 k**), which is exactly what the R=2 split consumes. Memory stops
being the constraint and the array finally binds.

## 3. But 4-bit packing is not a feeder change

Halving the buffer format only pays if the **PE consumes both nibbles per
cycle**. If it still does one 8-bit MAC per cycle, the second weight is
discarded, the stream length is unchanged, and the entire gain evaporates.

So "4-bit packing" is really **"a 4-bit MAC datapath"** — a new multiplier and
a new numeric contract. That reorders the list.

## 4. Recommendation

| Order | Change | Why here |
|---|---|---|
| **1** | **Widen the load port to 2 indices/clock** | cheap and mechanical; a prerequisite for everything below |
| **2** | **A-multicast from L2** | removes the 28× duplicated A traffic; an interconnect change |
| 3 | 4-bit MAC datapath | largest single gain, but it invalidates the golden model and every bit-exact test |

**Do 1 and 2 now.** They are structural, they do not touch the numeric
contract, and together they take the memory ceiling from 1,063 to 1,630 tok/s —
above the array's R=1 limit, which makes the array the binding constraint for
the first time.

**Do not start the 4-bit datapath yet.** It is worth 1,882 tok/s (array-bound,
the best any of these can do), but it invalidates `model/precision.py`'s
contract and every bit-exact test in the repository. That is a project, not a
step, and it should follow a working int8 memory path rather than precede it.

## 5. The ceiling nobody has raised

Even the best row here is **1,882 tok/s**, and that is the array's own limit at
R=2. None of the memory work changes it. If the product needs more than that,
the next question is not memory at all — it is array shape, again.
