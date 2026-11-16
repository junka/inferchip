`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// a_broadcast -- one activation stream, N identical copies.
//
// WHY THIS EXISTS
// Decode at batch 1 is a GEMV: the arrays split the N dimension of the weight
// matrix, so every array needs the SAME activation vector A[k]. Fetching it
// once per array costs 28x the necessary L2 read bandwidth -- 4.93 GB/token
// against 0.099 GB of real activations.
//
// model/l2.py has assumed broadcast_a=True since it was written; nothing in
// RTL implemented it. This is that block.
//
// WHAT IT IS, HONESTLY
// Logically it is a net: one input bus, N output buses, no gates. Synthesis
// will report zero added cells and that is the correct answer -- the cost is
// WIRE, not logic. At S=128 and N=28 the fanout carries 3.5 KB/cycle, and how
// that routes is a place-and-route question this project cannot answer yet.
//
// The block therefore exists to make the contract explicit and testable:
//
//   1. every consumer sees byte-identical data on the same cycle
//   2. `ready` is the AND of all consumers, so no array advances while any
//      other is stalled -- they must stay in lockstep or A and B lose
//      alignment
//   3. a consumer can be deselected (MASK), so the fanout does not require a
//      power-of-two count
//
// WHY LOCKSTEP MATTERS
// Each array consumes A[k] and its own B[:,k] on the same cycle. If one array
// runs ahead, its k index no longer matches the broadcast A and products are
// computed from mismatched operands. The AND-tree on ready is what prevents
// that, and it is the one piece of real logic here.

`default_nettype none

module a_broadcast #(
    parameter int S     = 8,     // bytes per operand vector (one per bank)
    parameter int N     = 4,     // number of consumers
    parameter int LANES = 1      // vectors per cycle (matches LD_WAYS)
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- single upstream stream ------------------------------------------
    input  wire                          in_valid,
    input  wire signed [8*S*LANES-1:0]   in_data,

    // ---- fanout ----------------------------------------------------------
    output wire [N-1:0]                  out_valid,
    output wire signed [8*S*LANES*N-1:0] out_data,

    // ---- which consumers are live ----------------------------------------
    // One bit per consumer; a zeroed bit is excluded from the ready AND so an
    // unused port cannot stall the rest.
    input  wire [N-1:0]                  mask,

    // ---- backpressure ----------------------------------------------------
    // All live consumers must be able to accept before anyone advances.
    input  wire [N-1:0]                  out_ready,
    output wire                          in_ready,

    // ---- observability ---------------------------------------------------
    // Cycles where the consumers disagreed. Must stay zero; a non-zero count
    // means the lockstep contract was broken, which silently corrupts results
    // rather than failing outright.
    output reg  [31:0]                   skew_events
);

    localparam int W = 8 * S * LANES;

    // ---- fanout -----------------------------------------------------------
    // Straight replication: consumer i's slice is a copy of the input. This is
    // deliberately written as a generate so the intent is visible, even though
    // it elaborates to wires.
    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : G_FAN
            assign out_data[W*i +: W] = in_data;
            assign out_valid[i]       = in_valid && mask[i];
        end
    endgenerate

    // ---- lockstep ---------------------------------------------------------
    // ready for a consumer that is masked off is forced high, so it never
    // holds the others back.
    wire [N-1:0] eff_ready = (out_ready | ~mask);
    assign in_ready = &eff_ready;

    // ---- skew detection ---------------------------------------------------
    // The contract is that all live consumers accept together. A consumer that
    // is valid but not ready while another is ready is the failure this block
    // exists to prevent, so count it rather than assume it cannot happen.
    wire any_ready   = |(eff_ready & mask);
    wire any_not     = |(mask & ~out_ready);
    wire skew_cycle  = in_valid && any_ready && any_not;

    always @(posedge clk) begin
        if (!rst_n)
            skew_events <= 32'd0;
        else if (skew_cycle)
            skew_events <= skew_events + 32'd1;
    end

endmodule

`default_nettype wire
