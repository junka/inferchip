`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// array_tile -- tile_sram + sys_array for a single k-block (N_KB = 1).
//
// Kept as the smallest end-to-end unit: load one k-block slice, stream it, read
// the accumulators. See array_layer.sv for the multi-k-block version, which is
// what a real layer uses.

`default_nettype none

module array_tile #(
    parameter int S       = 8,
    parameter int K_BLOCK = 64,
    parameter int W_ACC   = 32,
    parameter int AW      = 8
) (
    input  wire                    clk,
    input  wire                    rst_n,

    input  wire                    ld_en,
    input  wire [AW-1:0]           ld_k,
    input  wire signed [8*S-1:0]   ld_a_data,
    input  wire signed [8*S-1:0]   ld_b_data,
    input  wire [1:0]              ld_buf_sel,

    input  wire                    start,
    output wire                    busy,
    output reg                     done,

    output wire signed [W_ACC*S*S-1:0] acc_packed
);

    wire                  en;
    wire                  step_en;
    wire signed [8*S-1:0] a_pack, b_pack;
    wire [15:0]           t_cycle;
    wire [1:0]            run_buf;
    wire [7:0]            run_kb;

    tile_sram #(.S(S), .K_BLOCK(K_BLOCK), .N_KB(1), .N_BUF(3), .AW(AW)) u_feed (
        .clk         (clk),
        .rst_n       (rst_n),
        .ld_en       (ld_en),
        .ld_k        (ld_k),
        .ld_a_data   (ld_a_data),
        .ld_b_data   (ld_b_data),
        .ld_buf_sel  (ld_buf_sel),
        .kb_ready    (3'b111),   // standalone tile: buffers always ready
        .start       (start),
        .active      (busy),
        .step_en     (step_en),
        .run_buf     (run_buf),
        .run_kb      (run_kb),
        .t_cycle     (t_cycle),
        .a_out_packed(a_pack),
        .b_out_packed(b_pack)
    );

    wire clear_w = (t_cycle == 16'd0) && busy;

    sys_array #(.S(S), .W_ACC(W_ACC)) u_array (
        .clk          (clk),
        .rst_n        (rst_n),
        .clear        (clear_w),
        .en           (en),
        .a_in_packed  (a_pack),
        .b_in_packed  (b_pack),
        .acc_packed   (acc_packed)
    );

    assign en = step_en;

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
