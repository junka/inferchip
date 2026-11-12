`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// sys_array -- S x S output-stationary INT8 systolic array.
//
// Scheduling contract (model/cycles.py is written against this, so it must be
// exact; sim/test_sys_array.py asserts it):
//
//   To compute one S x S tile of C = A @ B with reduction depth K:
//
//     cycle 0        driver pulses `clear` (one cycle, into the top-left PE)
//     cycle t        driver presents
//                      a_in[r] = A[r][t-r]   for 0 <= t-r < K, else 0
//                      b_in[c] = B[t-c][c]   for 0 <= t-c < K, else 0
//                    for t = 0 .. K-1+S-1
//     cycle K-1+r+c  PE(r,c) has finished its accumulation
//     cycle K-1+2(S-1) the last PE finishes (the `done` wavefront)
//
//   Issue cost per K-deep tile: exactly K + S - 1 cycles.
//
// Skew lives in the driver, not here: A[r][k] enters row r on cycle k+r via the
// driver's presentation, and flows right one PE per cycle. B flows down the same
// way. The array itself is a plain mesh with zero muxing, which is what makes it
// fast and verifiable.
//
// The `clear` signal is a *wavefront* too: it is injected at PE(0,0) and passed
// right and down, arriving at PE(r,c) at cycle r+c -- the same cycle as that
// PE's first real product. See mac_pe.sv for why this is the right alignment.

`default_nettype none

module sys_array #(
    parameter int S     = 8,     // array side; 8 for sim, 128 for the real part
    parameter int W_ACC = 32
) (
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          clear,   // one cycle, into PE(0,0)
    input  wire                          en,      // advance one MAC step
    // Per-row A injection, packed: row r occupies a_in_packed[8*r +: 8].
    // Packed rather than unpacked arrays because Icarus has uneven support for
    // unpacked ports, and packed ports map directly onto the row wires.
    input  wire signed [8*S-1:0]         a_in_packed,
    // Per-column B injection, packed: column c occupies b_in_packed[8*c +: 8].
    input  wire signed [8*S-1:0]         b_in_packed,
    // Accumulators, packed row-major: C[r][c] = acc_packed[W_ACC*(r*S+c) +: W_ACC]
    output wire signed [W_ACC*S*S-1:0]   acc_packed
);

    // a_h[r][c] : A operand arriving at PE(r,c) from the left.
    // b_v[r][c] : B operand arriving at PE(r,c) from above.
    wire signed [7:0] a_h [S][S];
    wire signed [7:0] b_v [S][S];

    // clear wavefront: clear_h[r][c] enters PE(r,c) from the left,
    //                 clear_v[r][c] from above.
    wire clear_h [S][S];
    wire clear_v [S][S];

    genvar r, c;
    generate
        for (r = 0; r < S; r = r + 1) begin : G_ROW
            for (c = 0; c < S; c = c + 1) begin : G_COL

                // ---- A operand: left edge from the row input -------------
                wire signed [7:0] a_pe_in;
                if (c == 0) begin : G_A_EDGE
                    assign a_pe_in = a_in_packed[8*r +: 8];
                end else begin : G_A_FLOW
                    assign a_pe_in = a_h[r][c-1];
                end

                // ---- B operand: top edge from the column input -----------
                wire signed [7:0] b_pe_in;
                if (r == 0) begin : G_B_EDGE
                    assign b_pe_in = b_in_packed[8*c +: 8];
                end else begin : G_B_FLOW
                    assign b_pe_in = b_v[r-1][c];
                end

                // ---- clear wavefront: top-left corner only ---------------
                wire clear_pe_in;
                if (r == 0 && c == 0) begin : G_CLR_ORIGIN
                    assign clear_pe_in = clear;
                end else if (r == 0) begin : G_CLR_TOP
                    assign clear_pe_in = clear_h[r][c-1];
                end else if (c == 0) begin : G_CLR_LEFT
                    assign clear_pe_in = clear_v[r-1][c];
                end else begin : G_CLR_MID
                    // Interior PEs are driven from above; the left neighbour
                    // carries the identical value, so either input is fine.
                    assign clear_pe_in = clear_v[r-1][c];
                end

                wire signed [W_ACC-1:0] acc_pe;

                mac_pe #(.W_ACC(W_ACC)) u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .clear_in  (clear_pe_in),
                    .en        (en),
                    .a_in      (a_pe_in),
                    .b_in      (b_pe_in),
                    .a_out     (a_h[r][c]),
                    .b_out     (b_v[r][c]),
                    .clear_out (clear_h[r][c]),
                    .acc_out   (acc_pe)
                );

                // Propagate the clear wavefront down as well as right.
                assign clear_v[r][c] = clear_h[r][c];

                assign acc_packed[W_ACC*(r*S + c) +: W_ACC] = acc_pe;

            end
        end
    endgenerate

endmodule

`default_nettype wire
