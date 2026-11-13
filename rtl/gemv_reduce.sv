`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// gemv_reduce -- combine R partial-sum rows into one output row.
//
// In GEMV mode sys_array splits the reduction across its first R rows: row r
// accumulates over k in [r*K/R, (r+1)*K/R) for every column. The S outputs that
// come out of the array are PARTIAL sums that must be added before they are
// results.
//
//   R=1  no reduction -- pass-through, and structurally free
//   R=2  one add per column
//   R=4  three adds per column, rebalanced by the tools into a tree
//
// WHY R=1 IS A SEPARATE GENERATE BRANCH:
//   the plain-GEMM case is the overwhelmingly common one and must cost exactly
//   what it did before this block existed. A first draft kept the storage and
//   the `(R>1) ? ... : 0` muxes in the R=1 path and synthesised 256 dangling
//   accumulator registers -- a parameterised block silently acquiring cost in
//   the path that should not have it. The bypass branch is there so that
//   assertion can never regress.
//
// WHY A SEPARATE BLOCK rather than logic inside sys_array:
//   the array is a plain mesh with zero muxing, which is what makes it fast
//   and verifiable (see sys_array.sv). Reduction is a different concern with a
//   different shape -- S parallel adders, log2(R) deep -- and belongs outside
//   the mesh.
//
// Packet size: one row of S accumulators per cycle, matching acc_drain's
// granularity, so a drain feeds this block directly.

`default_nettype none

module gemv_reduce #(
    parameter int S     = 8,
    parameter int W_ACC = 32,
    parameter int R     = 2      // split factor; 1 = pass-through
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- partial sums in ------------------------------------------------
    input  wire                          in_valid,
    input  wire [7:0]                    in_row,   // which split-row this is
    input  wire signed [W_ACC*S-1:0]     in_data,

    // ---- reduced row out -------------------------------------------------
    output reg                           out_valid,
    output reg  [7:0]                    out_row,
    output wire signed [W_ACC*S-1:0]     out_data,

    // ---- status ----------------------------------------------------------
    output reg                           done_r
);

    generate
        // ------------------------------------------------------------------
        // R = 1: pass-through. No storage, no adders, one pipe register.
        // ------------------------------------------------------------------
        if (R == 1) begin : G_BYPASS
            always @(posedge clk) begin
                if (!rst_n) begin
                    out_valid <= 1'b0;
                    out_row   <= 8'd0;
                    done_r    <= 1'b0;
                end else begin
                    out_valid <= in_valid;
                    out_row   <= in_row;
                    done_r    <= in_valid;
                end
            end
            assign out_data = in_data;
        end

        // ------------------------------------------------------------------
        // R > 1: buffer R rows, then emit their column-wise sum.
        // ------------------------------------------------------------------
        else begin : G_REDUCE
            // Flat array: Icarus crashes on 2-D unpacked arrays, and a flat
            // one maps directly onto R x S accumulator registers.
            reg signed [W_ACC-1:0] part [0:R*S-1];
            reg [7:0] got;

            // Storage is written per-element in generated always blocks, not
            // in a for-loop inside one block: Verilator rejects "delayed
            // assignment to array inside for loops" (BLKLOOPINIT), even though
            // Icarus accepts it. Elaborating the loop away is also what the
            // hardware looks like -- R*S independent registers.
            genvar ei, ej;
            for (ei = 0; ei < R; ei = ei + 1) begin : G_PART_ROW
                for (ej = 0; ej < S; ej = ej + 1) begin : G_PART_COL
                    always @(posedge clk) begin
                        if (!rst_n)
                            part[ei*S + ej] <= {W_ACC{1'b0}};
                        else if (in_valid && in_row == ei)
                            part[ei*S + ej] <= in_data[W_ACC*ej +: W_ACC];
                    end
                end
            end

            always @(posedge clk) begin
                if (!rst_n)
                    got <= 8'd0;
                else if (in_valid && in_row < R)
                    // Input arrives one row per cycle in order, so a counter
                    // is enough -- no need to track which rows landed.
                    got <= (got == R - 1) ? 8'd0 : got + 8'd1;
            end

            // Complete set lands on the cycle `got` wraps to 0; the sum is
            // valid on the following cycle, which is when `full` is seen.
            reg full;
            always @(posedge clk) begin
                if (!rst_n)
                    full <= 1'b0;
                else
                    full <= in_valid && (got == R - 1);
            end

            always @(posedge clk) begin
                if (!rst_n) begin
                    out_valid <= 1'b0;
                    out_row   <= 8'd0;
                    done_r    <= 1'b0;
                end else begin
                    out_valid <= full;
                    out_row   <= 8'd0;
                    done_r    <= full;
                end
            end

            // ---- column-wise sum ---------------------------------------
            // R is a parameter, so the unused terms elaborate away: R=2
            // synthesises one adder per column, R=4 three (rebalanced).
            wire signed [W_ACC-1:0] sum_col [0:S-1];

            genvar c;
            for (c = 0; c < S; c = c + 1) begin : G_COL
                wire signed [W_ACC-1:0] s0 = part[0*S + c];
                wire signed [W_ACC-1:0] s1 = part[1*S + c];
                wire signed [W_ACC-1:0] s2 = (R > 2) ? part[2*S + c]
                                                     : {W_ACC{1'b0}};
                wire signed [W_ACC-1:0] s3 = (R > 3) ? part[3*S + c]
                                                     : {W_ACC{1'b0}};
                assign sum_col[c] = s0 + s1 + s2 + s3;
            end

            genvar k;
            for (k = 0; k < S; k = k + 1) begin : G_OUT
                assign out_data[W_ACC*k +: W_ACC] = sum_col[k];
            end
        end
    endgenerate

endmodule

`default_nettype wire
