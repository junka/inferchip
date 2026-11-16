`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// multi_array -- N arrays splitting N, sharing one activation stream.
//
// This is the first multi-array assembly in the project, and it exists to make
// one architectural fact concrete: **in decode, the arrays divide the weight
// matrix's N dimension, so they all need the same A and a different B.**
//
//   A[k]   one vector, fanned out to every array   -> 1 fetch
//   B_j[k] array j's own weight columns            -> 1 fetch per array
//
// Fetching A per array is what the old single-array view implied; at 28 arrays
// it is 28x the activation traffic. Here A enters the top level once and is
// broadcast.
//
// WHY THIS DOES NOT NEED a_broadcast.sv
// That block is the general N-way fanout with an explicit ready AND-tree. At
// this level the arrays are started together and advance in lockstep by
// construction -- identical parameters, identical control -- so the fanout is
// a wire and the AND-tree has nothing to arbitrate. a_broadcast.sv remains the
// right block for a design where arrays can slip; this assembly is the simpler
// case and is written that way rather than instantiating machinery it does not
// need.
//
// The lockstep is a property of the control, not a coincidence, and the
// testbench asserts it: every array must finish on the same cycle. If they
// ever diverged, A and B would no longer describe the same k and the products
// would be quietly wrong.

`default_nettype none

module multi_array #(
    parameter int S       = 8,
    parameter int K_BLOCK = 64,
    parameter int N_KB    = 4,
    parameter int N       = 2,      // number of arrays (N dimension split)
    parameter int W_ACC   = 32,
    parameter int AW      = 8,
    parameter int R_SPLIT = 1,
    parameter int LD_WAYS = 1,
    // See tile_sram: 0 = buffers assumed always ready (the standalone benches),
    // 1 = the array stalls until the loader marks a k-block complete. A real
    // chain sets 1; without it a slow loader corrupts the result silently.
    parameter int READY_CHECK = 0
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- load -----------------------------------------------------------
    input  wire                          ld_en,
    input  wire [AW-1:0]                 ld_k,
    input  wire [1:0]                    ld_buf_sel,
    // ONE activation stream for every array.
    input  wire signed [8*S*LD_WAYS-1:0] ld_a_data,
    // One weight stream per array, concatenated: array j occupies
    // b_in[8*S*LD_WAYS*j +: 8*S*LD_WAYS].
    input  wire signed [8*S*LD_WAYS*N-1:0] ld_b_data,
    // One readiness triple, shared: every array loads the same k-blocks in
    // lockstep, so they cannot disagree about which buffers are complete.
    input  wire [2:0]                    kb_ready,

    // ---- control ---------------------------------------------------------
    input  wire                          start,
    output wire [N-1:0]                  busy,
    output wire [N-1:0]                  done,
    // Reduction finished on every array on the SAME cycle. This is the
    // lockstep guarantee; a pulse here is the only legal moment to drain.
    output wire                          all_done,

    // ---- drain -----------------------------------------------------------
    input  wire                          drain,
    output wire [N-1:0]                  drain_valid,
    output wire [N-1:0]                  drain_done,
    // Rows are per(array, row); the caller reads them as it drains.
    output wire signed [W_ACC*S*N-1:0]   drain_data,

    // ---- observability ---------------------------------------------------
    // Set once any array reports done while another has not. Must stay zero.
    output reg                           lockstep_error,
    // Any array waiting on an incomplete buffer. They share control, so the
    // counter is the worst case across arrays (only one can be nonzero).
    output wire [31:0]                   starve_cycles,
    // k-block being streamed. Exported because it is the loader's only view
    // of how far the reduction has progressed, and the token for restarting.
    output wire [7:0]                    ld_kb,
    // Union of the buffers being read across arrays. In lockstep they agree,
    // so this is the same value N times; a union rather than an AND so that a
    // momentary divergence blocks writes instead of permitting one.
    output wire [2:0]                    rd_buf_mask
);

    localparam int LB = 8 * S * LD_WAYS;   // bytes per array's operand lane

    // Every array sees the same `kb_ready` and the same control, so at most
    // one of these is nonzero at a time; an OR is exact and costs N/2 narrower
    // adders than a sum would.
    wire [32*N-1:0] starve_all;
    wire [3*N-1:0]  rd_mask_all;
    reg  [2:0]      rd_mask_or;
    integer mi;
    always @* begin
        rd_mask_or = 3'd0;
        for (mi = 0; mi < N; mi = mi + 1)
            rd_mask_or = rd_mask_or | rd_mask_all[3*mi +: 3];
    end
    assign rd_buf_mask = rd_mask_or;
    reg  [31:0]     starve_any;
    integer si;
    always @* begin
        starve_any = 32'd0;
        for (si = 0; si < N; si = si + 1)
            starve_any = starve_any | starve_all[32*si +: 32];
    end
    assign starve_cycles = starve_any;


    genvar j;
    generate
        for (j = 0; j < N; j = j + 1) begin : G_ARR
            wire signed [W_ACC*S-1:0] drow;
            wire signed [W_ACC*S*S-1:0] acc_unused;
            wire [31:0] starve_j;
            wire [2:0]  rd_mask_j;
            wire [7:0]  ld_kb_j;

            array_layer #(
                .S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .W_ACC(W_ACC), .AW(AW),
                .R_SPLIT(R_SPLIT), .LD_WAYS(LD_WAYS),
                .READY_CHECK(READY_CHECK)
            ) u_arr (
                .clk         (clk),
                .rst_n       (rst_n),
                .ld_en       (ld_en),
                .ld_k        (ld_k),
                .ld_a_data   (ld_a_data),                  // shared
                .ld_b_data   (ld_b_data[LB*j +: LB]),      // per array
                .ld_buf_sel  (ld_buf_sel),
                .kb_ready    (kb_ready),
                .start       (start),
                .busy        (busy[j]),
                .done        (done[j]),
                .ld_kb       (ld_kb_j),
                .drain       (drain),
                .drain_busy  (),
                .drain_valid (drain_valid[j]),
                .drain_row   (),
                .drain_data  (drow),
                .drain_done  (drain_done[j]),
                .acc_packed  (acc_unused),
                .starve_cycles(starve_j),
                .rd_buf_mask (rd_mask_j)
            );

            assign drain_data[W_ACC*S*j +: W_ACC*S] = drow;
            assign starve_all[32*j +: 32] = starve_j;
            assign rd_mask_all[3*j +: 3]  = rd_mask_j;
            // All arrays stream the same k-block in lockstep; take array 0.
            if (j == 0) assign ld_kb = ld_kb_j;
        end
    endgenerate

    assign all_done = &done;

    // ---- lockstep monitor -------------------------------------------------
    // Any array finishing while another has not means they diverged. That is
    // a design error, not a runtime condition, so it latches rather than
    // being retried.
    always @(posedge clk) begin
        if (!rst_n)
            lockstep_error <= 1'b0;
        else if ((|done) && !(&done))
            lockstep_error <= 1'b1;
        else if (&done)
            lockstep_error <= lockstep_error;   // hold; cleared only by reset
    end

endmodule

`default_nettype wire
