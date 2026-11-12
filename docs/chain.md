# The full memory chain

`make chain` — `model/memory_chain.py`, `tests/test_memory_chain.py`.

This answers two questions that were open: **should L2 be designed now, or the
whole chain together?** and **is there a faster link than PCIe?**

Short answers: design the chain's *contract* now and L2's internals later; and
a faster link buys almost nothing here, for a reason that is not about speed.

---

## 1. The chain, in numbers

At 1.5 GHz, bytes/cycle and GB/s per hop:

| Hop | B/cycle | GB/s | Latency | Source | Role |
|---|---|---|---|---|---|
| registers → L1 | 14,336 | 21,504 | ~0 ns | **RTL** | feed the array every cycle |
| L2 → L1 | 133 | 200 | 15 ns | model | refill local buffers |
| DRAM → L2 | 171 | 256 | 100 ns | model | prefetch ahead of the arrays |
| PCIe → DRAM | 21 | 32 | 500 ns | assumption | load weights, once per boot |

Two orders of magnitude from L1 to L2, then a further 8× from DRAM to PCIe.
That gradient *is* the hierarchy.

Note the third row is a **capability**, not a requirement: DRAM can do 171
B/cycle but the L2→L1 demand at this tiling is only 133. Nothing in the
compute path is DRAM-bandwidth-bound as currently scheduled.

## 2. It is two paths, not one

```
COMPUTE PATH   DRAM <-> L2 <-> L1      per token, latency-critical, 256 GB/s class
LOADING PATH   host -> PCIe -> DRAM    per boot, bulk, best-effort, 32 GB/s
```

They share device DRAM and have **opposite requirements**. A naive shared
arbitration policy means either a weight load starves a decode step, or a decode
burst starves a model load. This is why the two must be separate request classes
at the DRAM controller, not one queue.

PCIe sits entirely on the loading path. One token's activation is ~5 KB, so the
hot path moves ~250 KB/s across PCIe at 50 tok/s. **It carries nothing during
inference.**

## 3. Why the weights must be device-resident

Decode reads the active parameter set once per token: 4.21 B params, which at
4 bit is 2.11 GB per token.

| tok/s | GB/s needed | PCIe Gen5 x8 (32 GB/s) |
|---|---|---|
| 10 | 21.1 | OK |
| 30 | 63.2 | **FAIL 2.0×** |
| 50 | 105.3 | **FAIL 3.3×** |

Host streaming fails by 2–3× even at 4 bit, and the LLM weights alone are 19.1
GB. **That is what the 24 GB of device DRAM is for** — it is not a capacity
convenience, it is the condition for running at all.

## 4. A real spec conflict: 24 GB is short

| | at 4 bit |
|---|---|
| LLM | 19.1 GB |
| DiT | 8.2 GB |
| **both** | **27.3 GB** |
| device DRAM in spec | 24 GB |
| **shortfall** | **3.3 GB** |

Each number was individually right. The 24 GB was chosen while only the LLM was
being sized; the DiT was added later and the sum was never re-checked. That is
the classic shape of this error — every term correct, the total wrong.

Three ways out, and they are a **product decision**:

| Option | Cost | Verdict |
|---|---|---|
| swap models | 0.26 s PCIe reload per switch | fatal if users alternate chat and image gen interactively |
| **32 GB device DRAM** | more LPDDR5X packages | **clean fix; DRAM is not the area constraint** |
| stream DiT per image | 0.26 s/image = 13% of a 2.05 s image | marginal, and contends with the LLM on the link |

Recorded as an open item. It changes the DRAM part.

## 5. Is there a faster link than PCIe?

Yes, several — and almost none of them change a decision.

| Link | GB/s/dir | Load both models | Enables host-resident weights? | Note |
|---|---|---|---|---|
| PCIe Gen5 x8 | 31.1 | 0.88 s | no | current spec: ubiquitous, licensable |
| PCIe Gen5 x16 | 62.1 | 0.44 s | no | 2×, same IP, more lanes |
| PCIe Gen6 x16 | 121.0 | 0.23 s | **yes** | PAM4 + FEC; newer/rarer controller IP |
| CXL 3.0 x16 | 121.0 | 0.23 s | **yes** | same PHY as Gen6; coherent semantics |
| NVLink 4 | 450.0 | 0.06 s | **yes** | NVIDIA-proprietary: **not licensable** |
| NVLink 5 | 900.0 | 0.03 s | **yes** | as above, needs their switch |
| Ethernet 800G | 100.0 | 0.27 s | no | packetised: 2–5 µs latency, needs NIC IP |

**Read the load-time column: every option only shortens a once-per-boot load.**
NVLink 5 turns 0.85 s into 0.03 s and changes nothing else, because inference
never reads host memory.

The only column that would change the architecture is *host-resident weights*,
and that needs ~105 GB/s. Gen6 x16 and NVLink clear it; PCIe Gen5 x16 does not.

### Three reasons to keep PCIe anyway

1. **Latency is irrelevant, bandwidth is not the constraint.** Host memory is
   touched on load, on long-context KV spill, and on expert offload — none on
   the per-token critical path.
2. **The IP constraint decides it.** You said no purchased IP. PCIe PHY is
   already an exception you must license (see `docs/spec-v0.1.md` §6); NVLink is
   not licensable to a third party at all. CXL uses the same PHY and buys
   nothing here (coherent memory is pointless when the host is cold storage).
   Ethernet is *worse* latency for a path where latency is the only real cost.
   A custom SerDes is not a realistic solo build.
3. **Ubiquity is the requirement.** A card that is not on every motherboard, in
   every server, with an existing driver stack, has no market — regardless of
   its bandwidth.

> **Where a fast link would actually matter:** multiple dies. But even there
> the usual argument does not apply, because MoE communicates *activations*
> (kilobytes), not weights. Dense tensor parallelism across dies is where it
> bites — a 4k prefill of the video DiT all-reduces 1.68 GB, which is 14 ms at
> 121 GB/s and 4 ms at 450 GB/s. That is a decision for when a second die
> exists, not now.

## 6. So: design L2 now?

| Element | Status | Value / blocker |
|---|---|---|
| L1 local SRAM | **BUILT** | 512 B/cyc/array, 192 KB |
| L1 ← L2 refill port | **DECIDED** | loader writes non-active buffer |
| L2 capacity | **DECIDED** | 64 MB |
| L2 read bandwidth | **DEPENDS** | 0.20–1.44 TB/s — set by the tiling policy |
| L2 banking / prefetch depth | **BLOCKED** | needs a scheduler model |
| DRAM capacity | **DECIDED** | 24 GB (short — see §4) |
| DRAM bandwidth | **DECIDED** | 256 GB/s (capability) |
| DMA descriptors / engine | **BLOCKED** | needs the L2↔DRAM transfer contract |
| PCIe | **DECIDED** | 8 lanes Gen5 = 32 GB/s |
| host memory role | **DECIDED** | cold storage for weights only |

**L2's read bandwidth spans 7× depending on whether weights are held across
M-tiles** — a scheduler decision to be made *above* it. Building L2 first would
mean building it twice.

### Design the contract now, the internals later

The contract is a descriptor: source region, destination buffer, length,
completion tag. That covers **host → DRAM** and **DRAM → L2**, which are genuine
DMA with real addressing.

It does **not** cover **L2 → L1**, and that distinction matters: `tile_sram`'s
load port already exists in RTL, is driven by the compute schedule rather than a
descriptor queue, and has no completion tag because there is nothing to wait on
— the loader writes a non-active buffer and the array adopts it at start.
Forcing it into the DMA model would add a mechanism where the hardware needs
none. **Unify the DRAM-path descriptors, not all three paths.**

### What blocks the rest is software, not hardware

- L2 banking and prefetch depth ← *what to prefetch*
- DMA engine sizing ← *the transfer contract*
- expert-gather strategy ← *MoE routing behaviour*

None of these can be resolved by writing RTL, because none is a hardware
question yet. They are all "what does the software ask for", and the software
does not exist. That is the real sequencing constraint: **the scheduler model
comes before the memory system, not after it.**
