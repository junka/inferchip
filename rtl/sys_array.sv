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
    parameter int W_ACC = 32,
    // GEMV mode: split the reduction across the first R_SPLIT rows.
    //
    // At batch 1 an S x S output-stationary array computes one useful row --
    // 127 of 128 rows idle, ~0.6% utilisation. Giving each of the first R rows
    // a *different k-chunk* of the same output uses them for real MACs, and a
    // reduction of log2(R) steps combines the partial sums.
    //
    // This cannot be done by widening the existing feed, because B flows DOWN
    // a column: every row would see the same k. The segments must each inject
    // their own B (and their own clear), which is why this parameter exists
    // rather than a wider port.
    parameter int R_SPLIT = 1
) (
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          clear,   // one cycle, into each segment head
    input  wire                          en,      // advance one MAC step
    // Per-row A injection, packed: row r occupies a_in_packed[8*r +: 8].
    // Packed rather than unpacked arrays because Icarus has uneven support for
    // unpacked ports, and packed ports map directly onto the row wires.
    input  wire signed [8*S-1:0]         a_in_packed,
    // Per-segment B injection. Segment r occupies
    // b_in_packed[8*(r*S + c) +: 8] for column c. With R_SPLIT=1 this is the
    // classic single top-edge row and the port is 8*S wide, so existing
    // instantiations are unchanged.
    input  wire signed [8*S*R_SPLIT-1:0] b_in_packed,
    // Accumulators, packed row-major: C[r][c] = acc_packed[W_ACC*(r*S+c) +: W_ACC]
    // Rows 0..R_SPLIT-1 hold PARTIAL sums in GEMV mode; rows >= R_SPLIT are
    // unused. The caller must reduce them (see gemv_reduce.sv).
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

                // ---- A operand -------------------------------------------------
                // GEMM: injected at the row's left edge and flows right, which
                // is how one activation reaches all S columns over S cycles.
                //
                // GEMV: A is ONE scalar per segment, needed by every column on
                // the same cycle. Letting it flow costs S-1 cycles of skew,
                // which would cut into the reduction (column c would lose c
                // MACs per k-block -- measured as the all-ones test returning
                // K-2c per column at N_KB=2). Broadcasting the row's scalar to
                // every column removes the skew entirely and keeps the run at
                // K/R + 2S-1.
                wire signed [7:0] a_pe_in;
                if (c == 0) begin : G_A_EDGE
                    assign a_pe_in = a_in_packed[8*r +: 8];
                end else if (R_SPLIT > 1 && r < R_SPLIT) begin : G_A_BCAST
                    // Broadcast ONLY in GEMV mode. With R_SPLIT=1 this branch
                    // must be unreachable, or row 0 stops flowing and every
                    // GEMM result breaks -- which it did, immediately.
                    assign a_pe_in = a_in_packed[8*r +: 8];
                end else begin : G_A_FLOW
                    assign a_pe_in = a_h[r][c-1];
                end

                // ---- B operand: top edge from the column input -----------
                // With R_SPLIT > 1 the first R rows each start their own
                // vertical segment, so every segment receives A[k] and B[k][c]
                // on the same cycle and the alignment holds regardless of r.
                wire signed [7:0] b_pe_in;
                if (r < R_SPLIT) begin : G_B_EDGE
                    assign b_pe_in = b_in_packed[8*(r*S + c) +: 8];
                end else begin : G_B_FLOW
                    assign b_pe_in = b_v[r-1][c];
                end

                // ---- clear wavefront -------------------------------------
                // GEMM: one wavefront from PE(0,0). PE(r,c) receives it at
                // cycle r+c, which is exactly when its first product arrives,
                // because A is injected at row r on cycle r and B at column c
                // on cycle c.
                //
                // GEMV: A is broadcast to every column and B is injected at
                // every column, so every PE in a segment produces its first
                // product on cycle 0. The clear must therefore reach them all
                // at cycle 0 too -- propagating it rightward would arrive at
                // column c on cycle c and lose c MACs (measured as the
                // all-ones test returning K-2c per column at N_KB=2).
                //
                // This makes a segment row LOOK unlike a systolic row, and it
                // is: in GEMV the S PEs of a segment are independent dot-product
                // units sharing one broadcast activation, not a chain.
                wire clear_pe_in;
                if (r == 0 && c == 0) begin : G_CLR_ORIGIN
                    assign clear_pe_in = clear;
                end else if (R_SPLIT > 1 && r < R_SPLIT) begin : G_CLR_SEG
                    assign clear_pe_in = clear;
                end else if (r == 0) begin : G_CLR_TOP
                    assign clear_pe_in = clear_h[r][c-1];
                end else if (c == 0) begin : G_CLR_LEFT
                    assign clear_pe_in = clear_v[r-1][c];
                end else begin : G_CLR_MID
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
