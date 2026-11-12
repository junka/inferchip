`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// mac_pe -- one processing element of the systolic array.
//
// Output-stationary: the accumulator lives here and never moves.
//   A flows left -> right, B flows top -> bottom.
//   PE(r,c) computes  acc += A[r][k] * B[k][c]  over k = 0..K-1.
//
// Accumulator initialisation uses a *clear wavefront*, not a broadcast pulse.
// This is the key scheduling trick and it is why the PE needs only one extra
// flip-flop:
//
//   The driver asserts `clear` at the array's top-left corner for one cycle.
//   Each PE registers clear and passes it to its right and lower neighbours, so
//   PE(r,c) receives it at cycle r+c -- exactly the cycle on which its first
//   useful product (k=0) arrives, because A[r][0] is injected at row r on cycle
//   r and B[0][c] at column c on cycle c, both reaching PE(r,c) at r+c.
//
//   Because the clear wavefront and the data wavefront advance one diagonal per
//   cycle, every PE loads on precisely its own first valid MAC. No per-PE delay
//   counter, no valid stream, no O(S^2) skew logic.
//
// Cycles before r+c may accumulate garbage (a and b from mismatched k), and
// cycles after the run inject zeros; both are harmless because the load at r+c
// overwrites everything accumulated before it, and zero products add nothing.
//
// INT8 * INT8 -> INT16 product, INT32 accumulate. Signed throughout.

`default_nettype none

module mac_pe #(
    parameter int W_ACC = 32
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    clear_in,   // diagonal wavefront: load acc
    input  wire                    en,         // advance one MAC step
    input  wire signed [7:0]       a_in,
    input  wire signed [7:0]       b_in,
    output reg  signed [7:0]       a_out,
    output reg  signed [7:0]       b_out,
    output reg                     clear_out,
    output wire signed [W_ACC-1:0] acc_out
);

    reg signed [W_ACC-1:0] acc;

    // int8 * int8 is exact in int16.
    wire signed [15:0] prod = a_in * b_in;
    wire signed [W_ACC-1:0] prod_ext = {{(W_ACC-16){prod[15]}}, prod};

    always @(posedge clk) begin
        if (!rst_n) begin
            a_out     <= 8'sd0;
            b_out     <= 8'sd0;
            clear_out <= 1'b0;
            acc       <= {W_ACC{1'b0}};
        end else if (en) begin
            // Operand and clear registers always advance in lock-step: that is
            // the systolic shift, and it keeps the clear wavefront aligned with
            // the data wavefront.
            a_out     <= a_in;
            b_out     <= b_in;
            clear_out <= clear_in;

            if (clear_in)
                acc <= prod_ext;        // first MAC of this tile: load
            else
                acc <= acc + prod_ext;  // accumulate
        end
    end

    assign acc_out = acc;

endmodule

`default_nettype wire
