import os
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
S=int(os.environ.get("ARRAY_S","4")); K_BLOCK=int(os.environ.get("K_BLOCK","16"))
LD=int(os.environ.get("LD_WAYS","1"))
@cocotb.test()
async def probe(dut):
    cocotb.start_soon(Clock(dut.clk,4,units="ns").start())
    dut.rst_n.value=0
    for n in ("ld_en","start","drain","kb_ready"):
        getattr(dut,n).value=0
    for n in ("ld_k","ld_buf_sel","ld_a_data","ld_b_data","ld_a_exp","ld_b_exp"):
        getattr(dut,n).value=0
    for _ in range(2): await RisingEdge(dut.clk)
    dut.rst_n.value=1; await RisingEdge(dut.clk)
    for k0 in range(0,K_BLOCK,LD):
        w=0
        for i in range(S*LD):
            w |= (0b0010 & 0xF) << (4*i)
        dut.ld_a_data.value=w; dut.ld_b_data.value=w
        dut.ld_k.value=k0; dut.ld_buf_sel.value=0; dut.ld_en.value=1
        await RisingEdge(dut.clk)
    dut.ld_en.value=0; dut.kb_ready.value=1
    dut.start.value=1; await RisingEdge(dut.clk); dut.start.value=0
    prev=None
    for t in range(120):
        await Timer(1,units="ns")
        cur=(int(dut.busy.value), int(dut.step_en.value),
             int(dut.u_feed.t_cycle.value), int(dut.done.value),
             int(dut.fp4_clear.value), 0)
        if prev is None or cur[:5]!=prev[:5] or t % 4 == 0:
            print(f"t={t:3d} busy={cur[0]} step={cur[1]} tc={cur[2]:2d} clr={cur[4]} a_in={cur[5]:x}")
            prev=cur
        await RisingEdge(dut.clk)
