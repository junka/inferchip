`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// sram_port -- a rate-limited read port, to make memory bandwidth measurable.
//
// WHY THIS EXISTS
// `tile_sram` reads all 2S banks combinationally every cycle, i.e. it assumes a
// memory with 2S read ports. Real SRAM banks have one port each, so the array's
// demand (S activation bytes + S weight bytes per cycle) has to be checked
// against what the memory can deliver. Until that check exists, the `sram_stall`
// term in model/cycles.py is zero *by construction* -- not because memory is
// free, but because nothing models it.
//
// HOW IT WORKS
// Credit accounting, in bytes. The port refills `PORT_BYTES` per clock up to
// `DEMAND_BYTES`; a step consumes `DEMAND_BYTES` when it proceeds. Starting from
// zero credit, a burst of DEMAND bytes therefore takes exactly
// ceil(DEMAND / PORT_BYTES) clocks, which is the `sram_ratio` the cycle model
// charges.
//
// Credit is refilled only while `enable` is high, and drops to zero when it is
// low. That is deliberate: an idle feeder's clocks are spent by the loader
// writing the next k-block through the same bank port, so the port must not
// pre-charge a free burst while nothing is streaming. With unconditional
// refill the idle load phase banked a whole burst, the first array step came
// free, and a 31-step reduction at ratio 4 measured 120 clocks against the
// model's 124. That looked like a modelling error; it was the port handing out
// bandwidth the banks do not have.
//
// The credit register must saturate at DEMAND_BYTES, not at some smaller
// constant: an earlier version capped it at 64 while DEMAND was 192, so `ready`
// was never asserted and the feeder hung forever. The saturating value has to be
// able to *hold* one full burst or the port deadlocks.
//
// This is a *model*, not a memory compiler: bandwidth only, no bank conflicts,
// no refresh, no latency. It answers one question -- what does real SRAM
// bandwidth cost in cycles -- and the counters make it observable.

`default_nettype none

module sram_port #(
    parameter int DEMAND_BYTES = 12,   // A bytes + B bytes for one array step
    parameter int PORT_BYTES   = 16    // bytes one clock can deliver
) (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        enable,       // an array step wants a burst
    output wire        ready,        // credit sufficient: step may proceed
    output wire        stalled,      // enable && !ready
    output wire [3:0]  ratio,        // ceil(DEMAND / PORT): clocks per step

    output reg  [31:0] step_count,
    output reg  [31:0] stall_count
);

    // Saturating credit register, wide enough to hold one whole burst.
    localparam int CW = (DEMAND_BYTES < 2) ? 1 : $clog2(DEMAND_BYTES + 1);

    reg [CW-1:0] credit;

    // Clocks per step, as a constant the top level can read out.
    localparam int RATIO = (PORT_BYTES <= 0) ? 1
                        : (DEMAND_BYTES + PORT_BYTES - 1) / PORT_BYTES;
    assign ratio = RATIO[3:0];

    // A bank delivers PORT_BYTES during the clock it is read, so the refill of
    // this cycle counts toward this cycle's step. Including it is what makes
    // DEMAND <= PORT stall-free; testing the stored credit alone cost one extra
    // clock on the very first step of every reduction.
    wire [CW:0] supply = {1'b0, credit} + PORT_BYTES;
    assign ready   = (supply >= DEMAND_BYTES[CW-1:0]);
    assign stalled = enable && !ready;

    wire spend = enable && ready;

    wire [CW:0] after_spend = spend
        ? (supply - DEMAND_BYTES[CW-1:0])
        : supply;

    always @(posedge clk) begin
        if (!rst_n) begin
            credit      <= {CW{1'b0}};
            step_count  <= 32'd0;
            stall_count <= 32'd0;
        end else if (!enable) begin
            // Idle: no bandwidth accrues. The loader owns the banks between
            // reductions, so the next reduction must pay for its first burst
            // like every other one.
            credit      <= {CW{1'b0}};
        end else begin
            // Saturate at DEMAND_BYTES: more credit than one burst is useless
            // and would overflow the register.
            credit <= (after_spend >= DEMAND_BYTES[CW-1:0])
                    ? DEMAND_BYTES[CW-1:0]
                    : after_spend[CW-1:0];
            if (spend)
                step_count <= step_count + 32'd1;
            if (stalled)
                stall_count <= stall_count + 32'd1;
        end
    end

endmodule

`default_nettype wire
