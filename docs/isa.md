# ISA v0.0 — placeholder, freeze at stage 1

Not written yet. Do not design RTL that assumes more than this.

## Principles

1. The command ISA is **documented and compiler-facing**, so the graph compiler
   is not reverse-engineered from RTL.
2. Commands are coarse: one command = one tiled GEMM or GEMV over a descriptor.
3. The scalar RISC-V core programs descriptors and handles control flow
   (expert routing decisions, barriers). It never issues per-MAC operations.

## Draft command set

| Op | Args | Meaning |
|---|---|---|
| `GEMM` | desc{A,B,C, M,N,K, src_fmt, dst_fmt, tile} | dense tiled GEMM into C |
| `GEMV` | desc{A,W,Y, K,N, fmt} | bandwidth-first matvec (decode) |
| `PREFETCH` | addr, bytes, region | bring weights into SRAM region |
| `EXPERT_GATHER` | router_scores, table_base | resolve top-k expert addresses |
| `ATTN` | desc{Q,K,V,scale,mask} | fused scores→softmax→AV (optional v1) |
| `BARRIER` | id | sync arrays/engines |
| `DMA` | src, dst, bytes | SRAM↔DRAM |

## Descriptor fields (draft)

```
struct desc {
    u64 a_addr, b_addr, c_addr;
    u32 m, n, k;
    u8  a_fmt, b_fmt, c_fmt;    // 0=int8,1=fp8e4m3,2=int4,3=fp4,...
    u8  block;                  // microscale block size, 0=per-tensor
    u16 tile_m, tile_n;
}
```

Freeze this before writing more than a testbench. Changing the descriptor layout
after the compiler exists costs a software rewrite.

## Open items

- Are FP4 exponents shared per 32-element block (MX) or per 16 (NVFP4)? This
  changes the descriptor and the SRAM read path. See spec §8 D6.
- Is attention a fused command or three GEMMs + a vector op? Fused wins ~30%
  bandwidth on prefill; costs a dedicated unit. Defer to stage 1.
