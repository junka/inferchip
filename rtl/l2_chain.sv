`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// l2_chain -- l2_loader driving multi_array, with nothing in between.
//
// Every block in this chain was verified standalone. This assembles them, and
// assembling them is not bookkeeping: it is the first place the two halves of
// the contract meet. Two things that did not exist before appear here.
//
// 1. FEEDBACK. The loader needs `run_kb` and `rd_buf_mask` from the arrays, and
//    the arrays need `kb_ready` from the loader. Neither block can produce the
//    other's input, so the loop closes only at this level. The `run_kb` path is
//    combinational -- it is the feeder's live counter -- which is what lets the
//    loader see a stall on the same cycle it happens.
//
// 2. START ORDER. The array must not begin streaming before the first k-block
//    is loaded. There is no clever handshake for this: `start` is held off
//    until the loader reports the first buffer ready. Trying to start both
//    together deadlocks, and the deadlock is not an error in either block --
//    the array legitimately refuses to read an unwritten buffer, and the
//    loader legitimately refuses to write a buffer being read.
//
// WHY `streaming` IS NOT JUST `busy`
// `busy` is the array's own view, and it is exactly what creates the deadlock:
// while the first block loads, busy is low, so the loader would be free to
// write anywhere -- including the buffer the array is about to read the moment
// it starts. `streaming` is therefore driven from the feeder's read mask, which
// names the buffers actually in use. It is high whenever any buffer is read.

`default_nettype none

module l2_chain #(
    parameter int S       = 8,
    parameter int K_BLOCK = 64,
    parameter int N_KB    = 4,
    parameter int N       = 2,
    parameter int W_ACC   = 32,
    parameter int AW      = 8,
    parameter int R_SPLIT = 1,
    parameter int LD_WAYS = 1,
    parameter int BASE_K  = 0,
    parameter int MAX_OUT = 4,
    // Fault injection: forcing this to 0 disables the load back-pressure. The
    // slow-memory test MUST then fail; if it passes, the test proves nothing.
    parameter int READY_CHECK = 1
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- control ---------------------------------------------------------
    input  wire                          start,
    output wire                          all_done,

    // ---- abstract L2 -----------------------------------------------------
    output wire [15:0]                   mem_addr,
    output wire                          mem_req,
    input  wire                          mem_valid,
    output wire                          mem_ready,
    input  wire signed [8*S*LD_WAYS-1:0] mem_a,
    input  wire signed [8*S*LD_WAYS*N-1:0] mem_b,

    // ---- drain -----------------------------------------------------------
    input  wire                          drain,
    output wire [N-1:0]                  drain_valid,
    output wire [N-1:0]                  drain_done,
    output wire signed [W_ACC*S*N-1:0]   drain_data,

    // ---- what the chain measured ----------------------------------------
    output wire [31:0]                   groups_loaded,
    output wire [31:0]                   starve_cycles,
    output wire [31:0]                   collision_events,
    output wire                          lockstep_error,
    // First reduction finished and the arrays have drained, so `start` may
    // pulse again without reloading from block 0.
    output wire                          idle
);

    wire                          ld_en;
    wire [AW-1:0]                 ld_k;
    wire [1:0]                    ld_buf_sel;
    wire signed [8*S*LD_WAYS-1:0] ld_a_data;
    wire signed [8*S*LD_WAYS*N-1:0] ld_b_data;

    wire [7:0]                    ld_kb;
    wire [2:0]                    rd_buf_mask;
    wire [2:0]                    kb_ready;
    wire                          load_done;

    // `streaming` is the feeder's read set, not the array's busy flag. See the
    // header: using `busy` here would let the loader write a buffer the array
    // is about to read, because busy is low while the first block loads.
    wire streaming = (rd_buf_mask != 3'd0);

    // The array may only start once the FIRST k-block is complete -- not once
    // everything is loaded. Waiting for `load_done` would serialise the whole
    // reduction (load all, then compute) and make triple buffering pointless;
    // it also deadlocks, because the loader's window stops it at N_BUF blocks
    // and `load_done` never arrives.
    //
    // Block 0 lands in buffer 0, so `kb_ready[0]` is exactly "the array may
    // begin".
    wire first_ready = kb_ready[0];
    reg  armed_q;     // a start has been requested and not yet issued
    reg  started_q;   // the array has been started at least once

    always @(posedge clk) begin
        if (!rst_n) begin
            armed_q   <= 1'b0;
            started_q <= 1'b0;
        end else if (start && !started_q) begin
            armed_q <= 1'b1;
        end else if (armed_q && first_ready) begin
            armed_q   <= 1'b0;
            started_q <= 1'b1;
        end else if (start) begin
            // Restart: reload from block 0.
            armed_q   <= 1'b1;
            started_q <= 1'b0;
        end
    end

    wire arr_start = armed_q && first_ready;

    l2_loader #(
        .S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N(N), .AW(AW),
        .LD_WAYS(LD_WAYS), .BASE_K(BASE_K), .MAX_OUT(MAX_OUT)
    ) u_ld (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (start),
        .run_kb           (ld_kb),
        .streaming        (streaming),
        .rd_buf_mask      (rd_buf_mask),
        .load_done        (load_done),
        .mem_addr         (mem_addr),
        .mem_req          (mem_req),
        .mem_valid        (mem_valid),
        .mem_ready        (mem_ready),
        .mem_a            (mem_a),
        .mem_b            (mem_b),
        .ld_en            (ld_en),
        .ld_k             (ld_k),
        .ld_buf_sel       (ld_buf_sel),
        .ld_a_data        (ld_a_data),
        .ld_b_data        (ld_b_data),
        .kb_ready         (kb_ready),
        .collision_events (collision_events),
        .starve_events    (),
        .overflow_events  (),
        .groups_loaded    (groups_loaded)
    );

    multi_array #(
        .S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N(N),
        .W_ACC(W_ACC), .AW(AW), .R_SPLIT(R_SPLIT), .LD_WAYS(LD_WAYS),
        .READY_CHECK(READY_CHECK)
    ) u_arr (
        .clk          (clk),
        .rst_n        (rst_n),
        .ld_en        (ld_en),
        .ld_k         (ld_k),
        .ld_buf_sel   (ld_buf_sel),
        .ld_a_data    (ld_a_data),
        .ld_b_data    (ld_b_data),
        .kb_ready     (kb_ready),
        .ld_kb        (ld_kb),
        .start        (arr_start),
        .busy         (),
        .done         (),
        .all_done     (all_done),
        .drain        (drain),
        .drain_valid  (drain_valid),
        .drain_done   (drain_done),
        .drain_data   (drain_data),
        .lockstep_error(lockstep_error),
        .starve_cycles(starve_cycles),
        .rd_buf_mask  (rd_buf_mask)
    );

    // `ld_kb` is the array's live k-block; the loader needs it as `run_kb`.
    // It is wired through the array's own port rather than duplicated here so
    // there is exactly one source of truth for which block is streaming.
    assign idle = started_q && !streaming && load_done;   // drained and quiet

endmodule

`default_nettype wire
