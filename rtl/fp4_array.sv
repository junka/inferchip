`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// fp4_array -- S x S output-stationary FP4 e2m1 systolic array.
//
// The scheduling contract is inherited verbatim from sys_array.sv, because
// cycles.py and the whole chain are written against it:
//
//     cycle 0        driver pulses `start`   (and `clear` for block 0)
//     cycle t        a_in[r] = A[r][t-r], b_in[c] = B[t-c][c]
//     issue cost     K + S - 1 cycles per K-deep tile
//
// WHAT IS DIFFERENT FROM sys_array, AND WHY
//
// 1. THE DATA LANES ARE FOUR BITS. e2m1 is a 4-bit code, so the mesh wires
//    halve. docs/fp4-datapath.md §4g measured that nibble packing costs the
//    same logic depth as byte lanes and halves the feeder's weight buffer, so
//    there is no reason to widen the mesh back to 8 bits.
//
// 2. THE BLOCK EXPONENT TRAVELS ALONG THE MESH, AND IT IS NOT OPTIONAL.
//    This is the finding this module exists to make concrete. A PE's scale is
//    E_A(r,i) + E_B(c,i) -- the row's activation block exponent plus the
//    column's weight block exponent -- and the obvious implementation is to
//    broadcast one exponent while it is constant. That cannot work at S=128:
//    the mesh skew is 2S-2 = 254 cycles, which is EIGHT microscaling blocks.
//    PE(0,0) is working on block i+7 while PE(127,127) is still on block i.
//    So each exponent is skewed exactly like the operand it belongs to: A's
//    exponent flows right with A, B's flows down with B, and the PE sums the
//    two it receives. That is the only version that is correct under skew.
//
// 3. THE EXPONENT MESH IS WIDER THAN THE DATA MESH. Each PE sees 4+4 data
//    bits and 8+8 exponent bits: 24 bits against int8's 16, i.e. 1.5x, despite
//    the data itself halving. This is the real cost of per-block scaling and
//    it is a wiring cost, not a logic one.
//
// 4. `start` IS SEPARATE FROM `clear`. clear marks a block boundary and there
//    is one per microscaling block; start marks the first one of a tile, where
//    the row accumulator must ZERO rather than accumulate. Both are wavefronts
//    on the same path as the operand they align with (see fp4_pe_block.sv for
//    why conflating them silently folds the previous tile's rows in).

`default_nettype none

module fp4_array #(
    parameter int S      = 8,
    parameter int W_ACC  = 32,
    parameter int F_BITS = 12,   // >=12 per docs/fp4-datapath.md §4d
    parameter int W_SCALE = 8,   // signed E8M0 exponent
    // GEMV: split the reduction across the first R_SPLIT rows, one
    // contiguous k-chunk per segment. R=1 is the classic skewed
    // reduction and leaves every port unchanged.
    //
    // This is the same three-way change sys_array makes, and for the same
    // reasons -- B injected per segment instead of flowing down from row 0,
    // A broadcast across a segment's columns instead of flowing right, and
    // clear/start injected at each segment head instead of one wavefront.
    // See sys_array.sv for the measurements that forced each one.
    parameter int R_SPLIT = 1
) (
    input  wire                          clk,
    input  wire                          rst_n,
    input  wire                          start,   // first block of a tile
    input  wire                          clear,   // any block boundary
    input  wire                          en,
    // Per-row A injection, 4 bits per row: row r occupies
    // a_code_packed[4*r +: 4]. Unsigned code; the sign is bit 3 of the nibble.
    input  wire [4*S-1:0]                a_code_packed,
    // Per-column B injection: column c occupies b_code_packed[4*c +: 4].
    input  wire [4*S*R_SPLIT-1:0]        b_code_packed,
    // Per-row A block exponent, per-column B block exponent. These are the
    // values that must arrive ALIGNED WITH THE CODE, which the driver
    // guarantees by presenting them on the same cycle.
    input  wire signed [W_SCALE*S-1:0]   a_exp_packed,
    input  wire signed [W_SCALE*S*R_SPLIT-1:0] b_exp_packed,
    // Accumulators, row-major: C[r][c] = acc_packed[W_ACC*(r*S+c) +: W_ACC],
    // in units of 2**-F_BITS.
    output wire signed [W_ACC*S*S-1:0]   acc_packed
);

    // Data flowing right (A) and down (B), one 4-bit code per edge.
    wire [3:0] a_h [S][S];
    wire [3:0] b_v [S][S];

    // Exponents flow on exactly the same topology as the operands they scale.
    // a_exp_h is a register (it is a skew stage, not a wire), so it is driven
    // from an always block below rather than assigned.
    reg  signed [W_SCALE-1:0] a_exp_h [S][S];
    // B's exponent must be SKEWED EXACTLY LIKE B's CODE, and this was a bug.
    // b_v is a register (fp4_pe_block's b_out), but b_exp_v was a wire, so B's
    // exponent arrived at PE(r,c) r cycles EARLY while B's code took r hops.
    // At S=4 every index still lined up (the offset stayed inside one block);
    // at S=8 PE(4,0) was scaled by E_A+E_B from the wrong k and read 262144
    // where 524288/4 was correct -- a clean half-off, exactly what a one-index
    // misalignment of the exponent looks like.
    //
    // So both exponent paths are registers, matching the operand they scale.
    reg  signed [W_SCALE-1:0] b_exp_v [S][S];

    // clear and start wavefronts.
    wire clear_h [S][S];
    wire clear_v [S][S];
    wire start_h [S][S];
    wire start_v [S][S];

    genvar r, c;
    generate
        for (r = 0; r < S; r = r + 1) begin : G_ROW
            for (c = 0; c < S; c = c + 1) begin : G_COL

                // ---- A code and its exponent: from the left edge -----------
                wire [3:0] a_pe_in;
                wire signed [W_SCALE-1:0] a_exp_pe_in;
                if (c == 0) begin : G_A_EDGE
                    assign a_pe_in     = a_code_packed[4*r +: 4];
                    assign a_exp_pe_in = a_exp_packed[W_SCALE*r +: W_SCALE];
                end else if (R_SPLIT > 1 && r < R_SPLIT) begin : G_A_BCAST
                    // A is ONE scalar per segment in a GEMV, needed by every
                    // column on the same cycle. Flowing it right would cost S-1
                    // cycles of skew and cut into the reduction (column c would
                    // lose c MACs -- sys_array measured exactly that). The
                    // broadcast must be gated on R_SPLIT>1: with R_SPLIT=1 it
                    // stops row 0 flowing and breaks every GEMM result.
                    assign a_pe_in     = a_code_packed[4*r +: 4];
                    assign a_exp_pe_in = a_exp_packed[W_SCALE*r +: W_SCALE];
                end else begin : G_A_FLOW
                    assign a_pe_in     = a_h[r][c-1];
                    assign a_exp_pe_in = a_exp_h[r][c-1];
                end

                // ---- B code and its exponent: from the top edge -------------
                wire [3:0] b_pe_in;
                wire signed [W_SCALE-1:0] b_exp_pe_in;
                if (r < R_SPLIT) begin : G_B_EDGE
                    // Each segment starts its own vertical section, so segment r
                    // receives column c of ITS OWN b array. With R_SPLIT=1 this
                    // is the top edge unchanged.
                    assign b_pe_in     = b_code_packed[4*(r*S + c) +: 4];
                    assign b_exp_pe_in =
                        b_exp_packed[W_SCALE*(r*S + c) +: W_SCALE];
                end else begin : G_B_FLOW
                    assign b_pe_in     = b_v[r-1][c];
                    assign b_exp_pe_in = b_exp_v[r-1][c];
                end

                // ---- the PE's scale is the SUM of the two block exponents ---
                // Summed here rather than inside the PE so each edge carries
                // only its own side's exponent -- the alternative is one mesh
                // per operand at double the exponent width.
                wire signed [W_SCALE-1:0] exp_sum = a_exp_pe_in + b_exp_pe_in;

                // ---- clear / start wavefronts ------------------------------
                // Same topology and the same skew as the data, so a PE's
                // boundary arrives when its own operands do. A broadcast would
                // arrive 254 cycles early at PE(127,127) -- eight blocks.
                wire clear_pe_in;
                wire start_pe_in;
                if (r == 0 && c == 0) begin : G_WF_ORIGIN
                    assign clear_pe_in = clear;
                    assign start_pe_in = start;
                end else if (R_SPLIT > 1 && r < R_SPLIT) begin : G_WF_SEG
                    // In GEMV every PE of a segment produces its first product
                    // on cycle 0, so its boundary has to arrive on cycle 0 too.
                    // Propagating it would reach column c on cycle c and lose c
                    // MACs.
                    assign clear_pe_in = clear;
                    assign start_pe_in = start;
                end else if (r == 0) begin : G_WF_TOP
                    assign clear_pe_in = clear_h[r][c-1];
                    assign start_pe_in = start_h[r][c-1];
                end else begin : G_WF_DOWN
                    assign clear_pe_in = clear_v[r-1][c];
                    assign start_pe_in = start_v[r-1][c];
                end

                wire signed [W_ACC-1:0] acc_pe;

                fp4_pe_block #(
                    .W_ACC   (W_ACC),
                    .F_BITS  (F_BITS),
                    .W_SCALE (W_SCALE)
                ) u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .clear_in  (clear_pe_in),
                    .start_in  (start_pe_in),
                    .en        (en),
                    .a_in      (a_pe_in),
                    .b_in      (b_pe_in),
                    .scale_exp (exp_sum),
                    .a_out     (a_h[r][c]),
                    .b_out     (b_v[r][c]),
                    .clear_out (clear_h[r][c]),
                    .start_out (start_h[r][c]),
                    // scale_out is the SUM this PE applied, which is NOT what
                    // the right-hand neighbour needs: that PE wants A's own
                    // exponent to add to its own B exponent. So A's exponent
                    // gets its own skew register below and this port is left
                    // open -- wiring scale_out across would compound the sums
                    // down the row.
                    .scale_out (),
                    .acc_out   (acc_pe)
                );

                // A's exponent: a plain skew register with the same travel as
                // a_h. Deliberately NOT the PE's scale_out.
                always @(posedge clk) begin
                    if (!rst_n)
                        a_exp_h[r][c] <= {W_SCALE{1'b0}};
                    else if (en)
                        a_exp_h[r][c] <= a_exp_pe_in;
                end

                // B's exponent: a register, for the same reason a_exp_h is --
                // it must take one hop per row like b_v does.
                always @(posedge clk) begin
                    if (!rst_n)
                        b_exp_v[r][c] <= {W_SCALE{1'b0}};
                    else if (en)
                        b_exp_v[r][c] <= b_exp_pe_in;
                end
                assign clear_v[r][c] = clear_h[r][c];
                assign start_v[r][c] = start_h[r][c];

                assign acc_packed[W_ACC*(r*S + c) +: W_ACC] = acc_pe;

            end
        end
    endgenerate

endmodule

`default_nettype wire
