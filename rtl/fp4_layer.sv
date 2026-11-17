`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// fp4_layer -- the FP4 reduction, assembled: feeder -> mesh -> drain.
//
// This is array_layer.sv for the FP4 datapath, and it is deliberately a
// SEPARATE module rather than a parameter on array_layer. The reason is the
// block exponent: it needs a channel that int8 has no use for, and threading a
// port through array_layer that every int8 user must leave unconnected would
// make the int8 block harder to read for a feature it never uses.
//
// WHAT IS THE SAME
// The scheduling contract, the triple-buffered feeder with skew, the drain
// protocol, and the back-pressure signals. All inherited unchanged, because
// `cycles.py` and the whole chain are written against them.
//
// WHAT IS DIFFERENT
// 1. `DATA_W=4` on the feeder: words hold 2*LD_WAYS codes.
// 2. The block exponent. This module takes it as a LOAD-SIDE input, i.e. the
//    exponent arrives with the k-block, in the same shape the codes do. That is
//    the `wide` channel of docs/fp4-datapath.md §4i lifted to the layer
//    boundary -- the loader presents it once per block and this block holds it
//    for the block's duration.
//
//    WHICH CHANNEL THIS IS: the exponent here is a separate narrow side-band
//    (`wide`), not the `shared` steal, because stealing a step requires the
//    feeder to know it is stealing and the array to know it must not shift --
//    a contract this module does not yet implement. §4i's recommendation was
//    `shared` on cost grounds; this module implements the simpler one and says
//    so, rather than silently pretending the cheap one is built.
// 3. `clear` vs `start`: one block boundary per microscaling block, and the
//    first of a tile zeroes acc_row (see fp4_pe_block.sv).

`default_nettype none

module fp4_layer #(
    parameter int S       = 8,
    parameter int K_BLOCK = 64,
    parameter int N_KB    = 4,
    parameter int W_ACC   = 32,
    parameter int AW      = 8,
    parameter int F_BITS  = 12,      // >=12 per docs/fp4-datapath.md §4d
    parameter int W_SCALE = 8,       // signed E8M0 exponent
    parameter int DATA_W  = 4,       // e2m1 code width
    parameter int M_BLOCK = 32,      // microscaling block length in k
    parameter int PIPELINE_DEPTH = 3,  // fp4_pe_block's rescale stages
    parameter int DEMAND_BYTES = 0,
    parameter int PORT_BYTES   = 64,
    parameter int LD_WAYS      = 1,
    parameter int READY_CHECK  = 0,
    // GEMV: split the reduction across the first R_SPLIT rows, one contiguous
    // k-chunk per segment. R=1 is the classic skewed reduction and leaves every
    // port unchanged.
    //
    // This is why the 4-bit project exists at all (hbm4-design-point §1e): R=2
    // doubles the array ceiling and was only affordable once the weights halved.
    // It also imposes a GEOMETRY constraint the elaboration check below enforces
    // -- see CEIL_KB_R.
    parameter int R_SPLIT      = 1
) (
    input  wire                              clk,
    input  wire                              rst_n,

    input  wire                              ld_en,
    input  wire [AW-1:0]                     ld_k,
    input  wire [DATA_W*S*LD_WAYS-1:0]       ld_a_data,
    input  wire [DATA_W*S*LD_WAYS-1:0]       ld_b_data,
    input  wire [1:0]                        ld_buf_sel,
    // Per-row A block exponent and per-column B block exponent for the block
    // being loaded. Load-side, presented alongside the codes.
    input  wire signed [W_SCALE*S-1:0]       ld_a_exp,
    input  wire signed [W_SCALE*S-1:0]       ld_b_exp,
    input  wire [2:0]                        kb_ready,

    input  wire                              start,
    output wire                              busy,
    output reg                               done,
    output wire [7:0]                        ld_kb,

    input  wire                              drain,
    output wire                              drain_busy,
    output wire                              drain_valid,
    output wire [7:0]                        drain_row,
    output wire signed [W_ACC*S-1:0]         drain_data,
    output wire                              drain_done,

    output wire [31:0]                       starve_cycles,
    output wire [2:0]                        rd_buf_mask
);

    wire                          step_en;
    // The array advances on step_en, NOT on busy: a stalled memory must
    // hold the wavefront still rather than shift operands through it.
    wire                          en;
    wire [1:0]                    run_buf;
    wire [7:0]                    run_kb;
    wire [15:0]                   t_cycle;
    // B is R_SPLIT segments wide: tile_sram presents one segment's weights per
    // array row-group, and with R_SPLIT>1 there are R of them. Leaving this at
    // DATA_W*S silently truncated 96 bits of B in the first R_SPLIT build --
    // the width mismatch is a WARNING from Icarus, not an error, and only the
    // elaboration assert above caught it.
    wire [DATA_W*S-1:0]           a_pack;
    wire [DATA_W*S*R_SPLIT-1:0]   b_pack;
    wire signed [W_ACC*S*S-1:0]   acc_packed;

    // ---- feeder -----------------------------------------------------------
    // DATA_W=4 is the whole difference from array_layer's feeder: same ports,
    // half the bits, one word per LD_WAYS indices either way (§4j).
    tile_sram #(.S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N_BUF(3), .AW(AW),
                .DEMAND_BYTES(DEMAND_BYTES), .PORT_BYTES(PORT_BYTES),
                .LD_WAYS(LD_WAYS), .READY_CHECK(READY_CHECK),
                .R_SPLIT(R_SPLIT), .DATA_W(DATA_W)) u_feed (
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

    // ---- block boundary generation ----------------------------------------
    // A microscaling block is M_BLOCK reduction indices long, so a boundary
    // falls every M_BLOCK steps of the stream. `clear` marks every one of them;
    // `start` marks only the first of the whole reduction, where acc_row must
    // zero instead of accumulate (fp4_pe_block.sv).
    //
    // Counting from `t_cycle` rather than from ld_k is deliberate: the array
    // consumes exactly one reduction index per supplied step, so t_cycle IS the
    // array's k position, and a boundary derived from it arrives at the right
    // PE at the right time for free -- the mesh provides the skew.
    //
    // M_BLOCK is a parameter, not hard-wired 32, because §4c showed block
    // length has no cycle cost -- so it is an accuracy knob and nothing else.
    localparam int MB_LOG2 = (M_BLOCK <= 1) ? 0 : $clog2(M_BLOCK);
    // Same geometry as tile_sram's SEG, so a config mismatch is an
    // elaboration error rather than a wrong number.
    localparam int CEIL_KB_R = (K_BLOCK + R_SPLIT - 1) / R_SPLIT;
    // Only exact powers of two are supported, and this is checked rather than
    // documented: a silent non-power-of-two would produce boundaries at
    // irregular spacing, which looks like an accuracy bug, not a config bug.
    initial begin
        if (M_BLOCK != (1 << MB_LOG2))
            $error("fp4_layer: M_BLOCK must be a power of two, got %0d",
                   M_BLOCK);
        // THE GEMV CONSTRAINT, WHICH IS NOT OBVIOUS AND IS SILENT WHEN BROKEN.
        //
        // With R_SPLIT > 1, tile_sram puts a DIFFERENT k-chunk in each of the
        // first R rows: segment j reads k = addr + j*SEG. If SEG is not a
        // multiple of M_BLOCK then the segments sit at different offsets
        // inside their microscaling blocks, and a boundary counted from
        // t_cycle -- which is ONE counter for the whole array -- lands at the
        // wrong point for every segment but the first.
        //
        // The failure mode is the bad one: the reduction still returns a
        // number, every block is still scaled, and the total is simply wrong by
        // an amount that depends on the offsets. Nothing stalls and nothing
        // goes X.
        //
        // `SEG` is ceil(K_BLOCK/R), the same expression tile_sram uses, so the
        // two blocks cannot disagree about the geometry.
        if ((CEIL_KB_R % M_BLOCK) != 0)
            $error("fp4_layer: M_BLOCK must divide ceil(K_BLOCK/R) or GEMV segment boundaries do not align");
    end

    // block_edge MUST BE A PULSE, NOT A LEVEL.
    //
    // t_cycle advances only on step_en, so on a stalled clock it holds its
    // value. `t_cycle[MB_LOG2-1:0] == 0` is therefore true for as many cycles
    // as the stall lasts -- and clear_w is what RESCALES the finished block into
    // acc_row. A two-cycle edge adds that block twice and every result comes
    // out at exactly 2x, which is what the first end-to-end run returned
    // (32 where 16 was correct).
    //
    // So the boundary is qualified by the step that ADVANCES t_cycle: at
    // t_cycle==0 block_edge is true for the step that moves to 1, and only
    // that step sees it.
    wire at_boundary = (M_BLOCK <= 1) ? 1'b1
                                     : (t_cycle[MB_LOG2-1:0] == {MB_LOG2{1'b0}});
    wire block_edge = at_boundary && step_en;
    wire clear_w = busy && block_edge;
    // start is the FIRST boundary of the reduction only. t_cycle < M_BLOCK is
    // true for exactly the step that leaves 0, so this stays a pulse as long as
    // block_edge is one.
    wire start_w = clear_w && (t_cycle < M_BLOCK);

    // ---- en, INCLUDING THE RESCALE DRAIN TAIL -----------------------------
    // step_en is the feeder's, and it falls when the stream ends. But the last
    // block boundary is INJECTED at the array's top-left, takes 2(S-1) cycles
    // to reach the last PE, and the rescale it triggers is itself
    // PIPELINE_DEPTH stages deep (fp4_pe_block.sv). So the far PEs need enabled
    // cycles AFTER step_en falls, or their final block never reaches acc_row.
    //
    // That was a real failure and it looked like an arithmetic bug: with S=4,
    // K_BLOCK=16, M_BLOCK=4 every PE returned 16 except PE(2,3), which returned
    // 12 -- exactly one microscaling block short. The shortfall grew with r+c,
    // which is what pointed at the tail rather than at the maths.
    //
    // Holding `en` past the stream is safe: tile_sram emits zero beyond the
    // reduction, so the extra shifts add nothing.
    localparam int DRAIN_TAIL = PIPELINE_DEPTH;
    reg [7:0] tail_cnt;

    always @(posedge clk) begin
        if (!rst_n)
            tail_cnt <= 8'd0;
        else if (busy || start)
            tail_cnt <= 8'd0;
        else if (tail_cnt < DRAIN_TAIL)
            tail_cnt <= tail_cnt + 8'd1;
    end

    // A TAIL CYCLE is one where the feeder has STOPPED but the pipeline must
    // keep shifting. `tail_cnt < DRAIN_TAIL` alone is also true BEFORE the
    // stream starts (counter at 0) and that version zeroed the entire run.
    // Qualifying by `!busy` fixes it, and `!step_en` keeps the definition tight.
    wire in_tail = !busy && !step_en && (tail_cnt < DRAIN_TAIL);
    assign en = step_en || in_tail;
    // AND THE TAIL MUST ADD NOTHING. Holding `en` re-enables the PEs, and
    // tile_sram still presents index K-1 to the skewed rows on those cycles
    // (its end test is `gk-j >= K`, which is satisfied later for larger j).
    // The first version therefore returned 17 where 16 was correct -- one
    // extra MAC, from exactly that repeat. Masking the operands to zero keeps
    // the shift and the rescale pipeline running while contributing nothing.
    wire [DATA_W*S-1:0] a_step = in_tail ? {DATA_W*S{1'b0}} : a_pack;
    wire [DATA_W*S-1:0] b_step = in_tail ? {DATA_W*S{1'b0}} : b_pack;

    // ---- the block exponent, held for the duration of its block -----------
    // The exponent arrives with the k-block load but is needed M_BLOCK steps
    // later, so it is latched at each block boundary. This is the layer-level
    // equivalent of fp4_pe_block's blk_exp: the scale travels with the data.
    reg signed [W_SCALE*S-1:0] a_exp_q, b_exp_q;

    always @(posedge clk) begin
        if (!rst_n) begin
            a_exp_q <= {W_SCALE*S{1'b0}};
            b_exp_q <= {W_SCALE*S{1'b0}};
        end else if (clear_w) begin
            a_exp_q <= ld_a_exp;
            b_exp_q <= ld_b_exp;
        end
    end

    fp4_array #(.S(S), .W_ACC(W_ACC), .F_BITS(F_BITS),
                .W_SCALE(W_SCALE)) u_array (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (start_w),
        .clear         (clear_w),
        .en            (en),
        .a_code_packed (a_step),
        .b_code_packed (b_step),
        .a_exp_packed  (a_exp_q),
        .b_exp_packed  (b_exp_q),
        .acc_packed    (acc_packed)
    );

    // ---- drain ------------------------------------------------------------
    // acc_drain is UNCHANGED. It slices W_ACC*S bits per row and never looks at
    // a scale, so it needs no knowledge that the value is in 2**-F_BITS units.
    // The caller interprets the unit; the drain only moves bits.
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

    // ---- done -------------------------------------------------------------
    // `busy` falls when the feeder has streamed the last step. done pulses one
    // cycle later, once, so the caller can start a drain -- the same protocol
    // array_layer uses, for the same reason (a drain during streaming would
    // read accumulators still being written).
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
