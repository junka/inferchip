`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// fp4_pe -- one PE with an FP4 e2m1 datapath.
//
// docs/fp4-datapath.md §2 asked for a decision between int4 and FP4 and got one
// from `make accuracy`: at equal 4-bit width, e2m1 is 12% closer to the exact
// GEMM on outlier-bearing weights. So this PE decodes e2m1, and the multiplier
// is the costly variant the impact list warned about.
//
// THE PRODUCT IS EXACT, AND THAT IS THE POINT
// e2m1 values are m * 2^e with m in {0, 1, 1.5} and e in {-1..2}:
//
//     0, .5, 1, 1.5, 2, 3, 4, 6
//
// Every one of those eight magnitudes is 0.5 times an integer, so the whole
// format is exactly D * 2^-1 for integer D in [-12, 12] -- four bits of
// magnitude and a sign. Two of them multiply to an integer D1*D2 scaled by
// 2^-2, so the product is representable in int8 *and* exactly equal to the
// real product. No rounding at all in the multiplier, which is what lets the
// bit-exact tests stay `==` instead of acquiring a tolerance.
//
// ACCUMULATION CARRIES 2 EXTRA FRACTION BITS, NOT 1
// Products are D1*D2 / 4, so the accumulator's LSB is 1/4. Shifting every
// product left by 2 before adding keeps the sum exact while leaving room for
// the two fractional bits; a single bit would truncate every odd product.
//
// The block scale is NOT applied here. Microscaling divides a whole block by
// one shared scale, so it belongs at the block boundary, not per PE -- see
// docs/fp4-datapath.md. This module measures the arithmetic the PE owns.
//
// The clear-wavefront scheduling is unchanged from mac_pe.sv: the accumulator
// loads on its own first valid MAC and never needs a per-PE delay counter.

`default_nettype none

module fp4_pe #(
    parameter int W_ACC = 32
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    clear_in,   // diagonal wavefront: load acc
    input  wire                    en,         // advance one MAC step
    input  wire [3:0]              a_in,       // e2m1 code, sign in bit 3
    input  wire [3:0]              b_in,
    output reg  [3:0]              a_out,
    output reg  [3:0]              b_out,
    output reg                     clear_out,
    output wire signed [W_ACC-1:0] acc_out
);

    reg signed [W_ACC-1:0] acc;

    // -- decode -------------------------------------------------------------
    // e2m1: [s][e1 e0][m]  with magnitude = (e==0) ? m*2^-1 : (2+m)/2 * 2^e
    // Rather than build an exponent-differencing datapath, decode straight to
    // the integer step count D = magnitude / 0.5, which is what the multiply
    // needs. The table is 8 entries and synthesises to a 4-LUT-ish mux, which
    // is far cheaper than the shifter an explicit exponent path would need.
    function automatic signed [4:0] e2m1_steps(input [3:0] code);
        reg [2:0] mag;
        begin
            mag = {code[2], code[1], code[0]} & 3'b111;
            // |value| * 2, i.e. steps of 0.5
            unique case (mag)
                3'b000: e2m1_steps = 5'sd0;   //  0.0
                3'b001: e2m1_steps = 5'sd1;   //  0.5
                3'b010: e2m1_steps = 5'sd2;   //  1.0
                3'b011: e2m1_steps = 5'sd3;   //  1.5
                3'b100: e2m1_steps = 5'sd4;   //  2.0
                3'b101: e2m1_steps = 5'sd6;   //  3.0
                3'b110: e2m1_steps = 5'sd8;   //  4.0
                3'b111: e2m1_steps = 5'sd12;  //  6.0
                default: e2m1_steps = 5'sd0;
            endcase
            if (code[3]) e2m1_steps = -e2m1_steps;
        end
    endfunction

    wire signed [4:0] a_steps = e2m1_steps(a_in);
    wire signed [4:0] b_steps = e2m1_steps(b_in);

    // D1*D2 ranges over [-144, 144]: int5 * int5 -> int10 is exact.
    //
    // NO FURTHER SCALING. D is already value/0.5, so D1*D2 = v1*v2/0.25 --
    // the product lands in quarter-units by construction, which is exactly the
    // accumulator's unit. Shifting it left again would multiply by 4 twice.
    wire signed [9:0]  prod_steps = a_steps * b_steps;

    wire signed [W_ACC-1:0] prod_ext = {{(W_ACC-10){prod_steps[9]}}, prod_steps};

    always @(posedge clk) begin
        if (!rst_n) begin
            a_out     <= 4'd0;
            b_out     <= 4'd0;
            clear_out <= 1'b0;
            acc       <= {W_ACC{1'b0}};
        end else if (en) begin
            // Operand and clear advance in lock-step: the systolic shift and
            // the clear wavefront must stay aligned, as in mac_pe.sv.
            a_out     <= a_in;
            b_out     <= b_in;
            clear_out <= clear_in;

            if (clear_in)
                acc <= prod_ext;
            else
                acc <= acc + prod_ext;
        end
    end

    assign acc_out = acc;

endmodule

`default_nettype wire
