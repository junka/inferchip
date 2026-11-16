`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// array_layer -- reduce over N_KB k-blocks as one continuous stream.
//
// The feeder streams the whole reduction without stopping, so the cost is
//
//     N_KB * K_BLOCK + 2*S - 1
//
// not N_KB * (K_BLOCK + 2*S - 1). At S=128, K_BLOCK=256, N_KB=20 that is 1.90x.
// The mechanism is double:
//   1. the array accumulator persists (clear fires once, at t=0);
//   2. the feeder has 3 buffers, so k-block i+1's fill overlaps k-block i's
//      drain -- see tile_sram.sv for why 2 buffers are not enough.
//
// LOAD PROTOCOL. `ld_buf_sel` says which of the three buffers the host should
// fill, and `ld_k` is the index *within* that k-block. The host fills a buffer
// whenever `ld_buf_sel` points somewhere other than `run_buf`, which is always
// true for two of the three.
//
// `ld_kb` reports which k-block the array is streaming, so the host knows which
// slice to fill next.

`default_nettype none

module array_layer #(
    parameter int S       = 8,
    parameter int K_BLOCK = 64,
    parameter int N_KB    = 4,
    parameter int W_ACC   = 32,
    parameter int AW      = 8,
    // Memory bandwidth model, passed through to tile_sram. Top levels that care
    // about frequency must be able to set these; leaving them unexposed made
    // the block un-configurable from above.
    parameter int DEMAND_BYTES = 0,
    parameter int PORT_BYTES   = 64,
    // GEMV mode: split K across the first R rows of the array and reduce them.
    //
    // At batch 1 an S x S tile computes one useful row, so 127 of 128 rows are
    // idle. Splitting K uses them, and the output tile becomes 1 x S instead of
    // S x S. With R_SPLIT=1 this block is byte-identical to before: the drain
    // interface below keeps its full S-row shape.
    parameter int R_SPLIT      = 1,
    // Reduction indices per load cycle, passed to tile_sram. LD_WAYS=1 keeps
    // every port width unchanged; LD_WAYS=2 halves the fill time, which is
    // what lets the R=2 split run at compute speed instead of load speed.
    parameter int LD_WAYS      = 1,
    // Pass-through of tile_sram's load back-pressure. 0 keeps every earlier
    // behaviour identical; a real chain sets it to 1 and drives `kb_ready`.
    parameter int READY_CHECK  = 0
) (
    input  wire                        clk,
    input  wire                        rst_n,

    input  wire                        ld_en,
    input  wire [AW-1:0]               ld_k,
    input  wire signed [8*S*LD_WAYS-1:0] ld_a_data,
    input  wire signed [8*S*LD_WAYS-1:0] ld_b_data,
    input  wire [1:0]                  ld_buf_sel,
    // Per-buffer "this k-block is complete". Only meaningful with READY_CHECK.
    input  wire [2:0]                  kb_ready,

    input  wire                        start,
    output wire                        busy,
    output reg                         done,
    output wire [7:0]                  ld_kb,     // k-block being streamed

    // ---- output drain: one row of C per cycle, S*W_ACC bits ---------------
    // `done` pulses when the reduction finishes; drive `drain` then to read C.
    // Rows are presented over S cycles instead of exposing the whole S*S
    // accumulator bus, which at S=128 would be 64 KB of unroutable wires.
    input  wire                        drain,
    output wire                        drain_busy,
    output wire                        drain_valid,
    output wire [7:0]                  drain_row,
    output wire signed [W_ACC*S-1:0]   drain_data,
    output wire                        drain_done,

    output wire signed [W_ACC*S*S-1:0] acc_packed,

    // Cycles the stream waited for a buffer the loader had not finished.
    output wire [31:0]                 starve_cycles,
    // Which buffers this step reads. Feeds the loader's write guard; see
    // tile_sram for why the loader cannot derive it.
    output wire [2:0]                  rd_buf_mask
);

    wire                  en;
    wire                  step_en;
    wire signed [8*S-1:0]          a_pack;
    wire signed [8*S*R_SPLIT-1:0]  b_pack;
    wire [15:0]           t_cycle;
    wire [1:0]            run_buf;
    wire [7:0]            run_kb;

    tile_sram #(.S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N_BUF(3), .AW(AW),
                .DEMAND_BYTES(DEMAND_BYTES), .PORT_BYTES(PORT_BYTES),
                .R_SPLIT(R_SPLIT), .LD_WAYS(LD_WAYS),
                .READY_CHECK(READY_CHECK)) u_feed (
        .clk         (clk),
        .rst_n       (rst_n),
        .ld_en       (ld_en),
        .ld_k        (ld_k),
        .ld_a_data   (ld_a_data),
        .ld_b_data   (ld_b_data),
        .ld_buf_sel  (ld_buf_sel),
        .kb_ready    (kb_ready),
        .start       (start),
        .active      (busy),
        .step_en     (step_en),
        .run_buf     (run_buf),
        .run_kb      (run_kb),
        .t_cycle     (t_cycle),
        .a_out_packed(a_pack),
        .b_out_packed(b_pack),
        .sram_steps  (),
        .sram_stalls (),
        .sram_ratio  (),
        .rd_buf_mask (rd_buf_mask),
        .starve_cycles(starve_cycles)
    );

    assign ld_kb = run_kb;

    // Clear exactly once, on the first cycle of the whole reduction. Because
    // mac_pe loads on clear_in and adds otherwise, every later k-block keeps
    // accumulating into the same 32-bit accumulators.
    wire clear_w = (t_cycle == 16'd0) && busy;

    sys_array #(.S(S), .W_ACC(W_ACC), .R_SPLIT(R_SPLIT)) u_array (
        .clk          (clk),
        .rst_n        (rst_n),
        .clear        (clear_w),
        .en           (en),
        .a_in_packed  (a_pack),
        .b_in_packed  (b_pack),
        .acc_packed   (acc_packed)
    );

    // `busy` says the reduction is in progress; `step_en` says this clock
    // actually supplies a step. The array must use the latter, or a stalled
    // memory would shift operands through the mesh without advancing.
    assign en = step_en;

    // ---- drain ------------------------------------------------------------
    // GEMM (R_SPLIT=1): S rows, unchanged.
    // GEMV (R_SPLIT>1): the output tile is 1 x S. Only rows 0..R-1 hold
    // partial sums; they are walked into gemv_reduce, which emits the single
    // result row. `drain_done` still pulses once, so the caller's protocol is
    // the same -- but only one row is valid, and rows >= R must be ignored.
    generate
        if (R_SPLIT == 1) begin : G_GEMM_DRAIN
            acc_drain #(.S(S), .W_ACC(W_ACC)) u_drain (
                .clk         (clk),
                .rst_n       (rst_n),
                .acc_packed  (acc_packed),
                .drain       (drain),
                .drain_busy  (drain_busy),
                .drain_row   (drain_row),
                .drain_data  (drain_data),
                .drain_valid (drain_valid),
                .drain_done  (drain_done)
            );
        end else begin : G_GEMV_DRAIN
            // Walk the R partial rows out of the array one per cycle, in the
            // same shape acc_drain presents them, and reduce as they arrive.
            localparam int RW2 = (S <= 2) ? 1 : $clog2(S);

            reg  [7:0]  row_r;
            reg         active_r;

            wire signed [W_ACC*S-1:0] row_data =
                acc_packed[W_ACC*S*row_r[RW2-1:0] +: W_ACC*S];

            wire        out_valid_w;
            wire [7:0]  out_row_w;
            wire signed [W_ACC*S-1:0] out_data_w;
            wire        reduce_done;

            always @(posedge clk) begin
                if (!rst_n) begin
                    row_r    <= 8'd0;
                    active_r <= 1'b0;
                end else if (drain) begin
                    active_r <= 1'b1;
                    row_r    <= 8'd0;
                end else if (active_r) begin
                    if (row_r == R_SPLIT - 1)
                        active_r <= 1'b0;
                    else
                        row_r <= row_r + 8'd1;
                end
            end

            assign drain_busy  = active_r;
            assign drain_valid = out_valid_w;
            assign drain_data  = out_data_w;
            assign drain_done  = reduce_done;
            assign drain_row   = 8'd0;   // GEMV produces exactly one row

            gemv_reduce #(.S(S), .W_ACC(W_ACC), .R(R_SPLIT)) u_reduce (
                .clk       (clk),
                .rst_n     (rst_n),
                .in_valid  (active_r),
                .in_row    (row_r),
                .in_data   (row_data),
                .out_valid (out_valid_w),
                .out_row   (out_row_w),
                .out_data  (out_data_w),
                .done_r    (reduce_done)
            );
        end
    endgenerate

    reg started_r;
    always @(posedge clk) begin
        if (!rst_n) begin
            done      <= 1'b0;
            started_r <= 1'b0;
        end else begin
            done <= 1'b0;
            if (start)
                started_r <= 1'b1;
            else if (started_r && !busy) begin
                done      <= 1'b1;
                started_r <= 1'b0;
            end
        end
    end

endmodule

`default_nettype wire
