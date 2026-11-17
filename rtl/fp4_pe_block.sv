`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// fp4_pe_block -- fp4_pe plus the microscaling block boundary.
//
// docs/fp4-datapath.md §4b framed the block scale as a throughput risk: "one
// extra multiply per block per PE = 1 per 32 MACs, and a serial dependency in
// the accumulate chain". §4e then cut the *state* cost to two accumulators.
// This module answers the remaining question -- does the per-block rescale cost
// CYCLES -- and the answer is that it costs none, for two reasons that both
// fall out of what MX actually is.
//
// 1. THE SCALE IS A POWER OF TWO. MX (and this project's precision.py) uses an
//    E8M0 shared block exponent, so `scale * acc_blk` is a BARREL SHIFT, not a
//    multiplier. The 3.1%-of-MACs multiply in §4b was never a multiply.
// 2. THE RESCALE RIDES ON A CYCLE THAT ALREADY EXISTS. The array already
//    asserts `clear_in` at the start of every reduction tile, and the clear
//    wavefront is what marks a block boundary. So the rescale is not a new
//    step in the accumulate chain -- it happens on the clear cycle, where the
//    accumulator was going to be overwritten anyway.
//
// TWO ACCUMULATORS (§4e)
//   acc_blk : the current block's code sum, in quarter units (fp4_pe's unit)
//   acc_row : every completed block, already scaled and added
// At a block boundary both update in one cycle. Non-blocking assignment is what
// makes that one step: acc_row reads the OLD acc_blk while acc_blk restarts, so
// the add and the restart cannot race.
//
// FRACTIONAL BITS (§4d)
// `rescale_cost()` measured that the rescale's only accuracy cost is
// truncation, and that >= 12 fractional bits makes it free against the 18.7%
// quantisation floor. F_BITS defaults to 12 for that reason and it is the
// parameter that carries the measurement into hardware.
//
// WHAT THIS MODULE DOES *NOT* FIX
// The 2S-1 skew that a NEW block's operands need to refill the array is a
// separate cost, counted in docs/fp4-datapath.md §4c (4.49x for block-32 vs
// block-256). This module measures only the arithmetic at the boundary.

`default_nettype none

module fp4_pe_block #(
    parameter int W_ACC   = 32,
    parameter int F_BITS  = 12,   // >acc_row fractional bits; §4d says >= 12
    parameter int W_SCALE = 8     // E8M0 block exponent, signed
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    clear_in,    // block boundary / tile start
    // DISTINCT FROM clear_in, AND THIS IS A REAL FINDING: clear_in marks BOTH
    // "start of a tile" and "boundary between blocks", and acc_row must be
    // ZEROED at the first and ACCUMULATED at the second. Without a separate
    // signal the array would carry the previous tile's rows into the next one
    // -- a wrong answer that looks plausible, which is the worst kind.
    input  wire                    start_in,    // first clear of a tile
    input  wire                    en,          // advance one MAC step
    input  wire [3:0]              a_in,        // e2m1 code, sign in bit 3
    input  wire [3:0]              b_in,
    // Exponent of THIS block, E8M0: the applied scale is 2**scale_exp. It is a
    // sum of the A-side and B-side block exponents, so the PE needs no
    // multiplier to combine them either. It travels with the clear wavefront.
    input  wire signed [W_SCALE-1:0] scale_exp,
    output reg  [3:0]              a_out,
    output reg  [3:0]              b_out,
    output reg                     clear_out,
    // start must travel the SAME path as clear, for the same reason: it is
    // meaningful only where the boundary it qualifies arrives.
    output reg                     start_out,
    output reg  signed [W_SCALE-1:0] scale_out,
    output wire signed [W_ACC-1:0] acc_out      // the finished row total
);

    // -- decode and multiply: identical to fp4_pe.sv -------------------------
    function automatic signed [4:0] e2m1_steps(input [3:0] code);
        reg [2:0] mag;
        begin
            mag = {code[2], code[1], code[0]} & 3'b111;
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
    wire signed [9:0] prod_steps = a_steps * b_steps;

    // Quarter units, as in fp4_pe.sv: D1*D2 is already value/0.25.
    wire signed [W_ACC-1:0] prod_ext = {{(W_ACC-10){prod_steps[9]}}, prod_steps};

    reg signed [W_ACC-1:0] acc_blk;   // current block, quarter units
    reg signed [W_ACC-1:0] acc_row;   // completed blocks, 2**-F_BITS units

    // THE SCALE MUST BE LATCHED, AND THIS WAS A REAL BUG
    // At a block boundary, `acc_blk` holds the PREVIOUS block's sum -- but
    // `scale_exp` on that same cycle is the NEW block's exponent, because the
    // array presents a block's exponent alongside its first operand. Using the
    // live input therefore scaled every block by its successor's exponent: a
    // one-block offset that produces a plausible-looking total (measured:
    // 16.0 where 12.0 was correct) rather than a wild one.
    //
    // So the exponent travels WITH the block, not with the cycle: latch it when
    // the block's operands load, apply the latch at the boundary.
    reg signed [W_SCALE-1:0] blk_exp;  // exponent of the block in acc_blk

    // -- the rescale: pipelined, because the boundary is 32 cycles apart -------
    //
    // WHY NOT ONE CYCLE. The shift-then-saturate chain measured 16 levels of
    // logic (make timing: fp4_pe 33 -> fp4_pe_block 49), making this the
    // longest path in the design -- longer than a whole layer's sequencer at
    // 43. Splitting it across registers is free *here* for a reason specific to
    // this block: a boundary occurs once per microscaling block (32 MACs), and
    // the array refills for 2S-1 cycles after one. So the rescale has ~255
    // cycles to complete and nothing reads acc_row in the meantime.
    //
    //   stage 1 (the boundary cycle) : capture the block sum and its exponent
    //   stage 2                      : barrel-shift and saturate
    //   stage 3                      : add into acc_row
    //
    // The add is then a plain register-to-register operand, so each stage is
    // one shift's or one adder's worth of depth rather than all three.
    //
    // A block sum of acc_blk quarter-units is worth acc_blk/4 * 2**E in real
    // units. In acc_row's unit (2**-F_BITS) that is acc_blk * 2**(E+F-2), so
    // the shift is E + F_BITS - 2. Both E and the shift can be negative, and a
    // negative shift amount is undefined-ish in Verilog without a warning, so
    // the amount is split into a left and a right case explicitly.
    localparam int W_EXT = W_ACC + F_BITS + W_SCALE;

    // -- stage 1: capture ----------------------------------------------------
    reg signed [W_ACC-1:0]   s1_sum;
    reg signed [W_SCALE-1:0] s1_exp;
    reg                      s1_strt;
    reg                      s1_vld;

    // -- stage 2: shift + saturate -------------------------------------------
    wire signed [W_SCALE-1:0] sh_raw =
        s1_exp + $signed(W_SCALE'(F_BITS)) - $signed(W_SCALE'(2));
    wire       sh_neg = sh_raw < 0;
    wire [7:0] sh_mag = sh_neg ? (-sh_raw) : sh_raw;

    wire signed [W_EXT-1:0] s1_ext =
        {{(W_EXT-W_ACC){s1_sum[W_ACC-1]}}, s1_sum};

    wire signed [W_EXT-1:0] s1_lsh =
        (sh_mag >= W_EXT) ? {W_EXT{1'b0}} : (s1_ext <<< sh_mag);
    wire signed [W_EXT-1:0] s1_rsh =
        (sh_mag >= W_EXT) ? {W_EXT{s1_ext[W_EXT-1]}} : (s1_ext >>> sh_mag);
    wire signed [W_EXT-1:0] s1_shifted = sh_neg ? s1_rsh : s1_lsh;

    // Saturation rather than wraparound. A wrapped accumulator looks like a
    // plausible small number, which is exactly the sort of bug that survives a
    // whole test suite; a saturated one is at least visibly wrong.
    wire signed [W_EXT-1:0] ext_max =
        $signed({{(W_EXT-W_ACC){1'b0}}, 1'b0, {(W_ACC-1){1'b1}}});
    wire signed [W_EXT-1:0] ext_min =
        $signed({{(W_EXT-W_ACC){1'b1}}, 1'b1, {(W_ACC-1){1'b0}}});

    wire signed [W_ACC-1:0] s2_val =
        (s1_shifted > ext_max) ? $signed({1'b0, {(W_ACC-1){1'b1}}}) :
        (s1_shifted < ext_min) ? $signed({1'b1, {(W_ACC-1){1'b0}}}) :
        s1_shifted[W_ACC-1:0];

    reg signed [W_ACC-1:0] s2_val_q;
    reg                    s2_strt;
    reg                    s2_vld;

    always @(posedge clk) begin
        if (!rst_n) begin
            a_out     <= 4'd0;
            b_out     <= 4'd0;
            clear_out <= 1'b0;
            start_out <= 1'b0;
            scale_out <= {W_SCALE{1'b0}};
            acc_blk   <= {W_ACC{1'b0}};
            acc_row   <= {W_ACC{1'b0}};
            blk_exp   <= {W_SCALE{1'b0}};
            s1_sum    <= {W_ACC{1'b0}};
            s1_exp    <= {W_SCALE{1'b0}};
            s1_strt   <= 1'b0;
            s1_vld    <= 1'b0;
            s2_val_q  <= {W_ACC{1'b0}};
            s2_strt   <= 1'b0;
            s2_vld    <= 1'b0;
        end else if (en) begin
            a_out     <= a_in;
            b_out     <= b_in;
            clear_out <= clear_in;
            start_out <= start_in;
            scale_out <= scale_exp;

            // ---- stage 1: at the boundary, capture the finished block -------
            // acc_blk holds the PREVIOUS block's sum on this cycle, and so does
            // blk_exp -- that pairing is the whole point of latching the
            // exponent with the data (see blk_exp's comment).
            s1_sum  <= acc_blk;
            s1_exp  <= blk_exp;
            s1_strt <= start_in;
            s1_vld  <= clear_in;

            // ---- stage 2: shift and saturate (s1_* are inputs here) ---------
            s2_val_q <= s2_val;
            s2_strt  <= s1_strt;
            s2_vld   <= s1_vld;

            // ---- stage 3: add into the row total ---------------------------
            // start_in ZEROES rather than accumulates: clear_in marks both a
            // tile start and a block boundary, and without the distinction the
            // array carries the previous tile's rows into the next one.
            if (s2_vld) begin
                if (s2_strt)
                    acc_row <= s2_val_q;
                else
                    acc_row <= acc_row + s2_val_q;
            end

            // The MAC side is untouched by the rescale's pipelining.
            if (clear_in) begin
                acc_blk <= prod_ext;
                blk_exp <= scale_exp;   // this block's exponent, latched
            end else begin
                acc_blk <= acc_blk + prod_ext;
            end
        end
    end

    assign acc_out = acc_row;

endmodule

`default_nettype wire
