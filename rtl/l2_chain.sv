`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// l2_chain -- l2_loader driving multi_array, with nothing in between.
//
// Every block in this chain was verified standalone. This assembles them, and
// assembling them is not bookkeeping: it is the first place the two halves of
// the contract meet. Two things that did not exist before appear here.
//
// 1. FEEDBACK. The loader needs `run_kb` and `rd_buf_mask` from the arrays, and
//    the arrays need `kb_ready` from the loader. Neither block can produce the
//    other's input, so the loop closes only at this level. The `run_kb` path is
//    combinational -- it is the feeder's live counter -- which is what lets the
//    loader see a stall on the same cycle it happens.
//
// 2. START ORDER. The array must not begin streaming before the first k-block
//    is loaded. There is no clever handshake for this: `start` is held off
//    until the loader reports the first buffer ready. Trying to start both
//    together deadlocks, and the deadlock is not an error in either block --
//    the array legitimately refuses to read an unwritten buffer, and the
//    loader legitimately refuses to write a buffer being read.
//
// WHY `streaming` IS NOT JUST `busy`
// `busy` is the array's own view, and it is exactly what creates the deadlock:
// while the first block loads, busy is low, so the loader would be free to
// write anywhere -- including the buffer the array is about to read the moment
// it starts. `streaming` is therefore driven from the feeder's read mask, which
// names the buffers actually in use. It is high whenever any buffer is read.

`default_nettype none

module l2_chain #(
    parameter int S       = 8,
    parameter int K_BLOCK = 64,
    parameter int N_KB    = 4,
    parameter int N       = 2,
    parameter int W_ACC   = 32,
    parameter int AW      = 8,
    parameter int R_SPLIT = 1,
    parameter int LD_WAYS = 1,
    parameter int MAX_OUT = 4,
    // Fault injection: forcing this to 0 disables the load back-pressure. The
    // slow-memory test MUST then fail; if it passes, the test proves nothing.
    parameter int READY_CHECK = 1
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- control ---------------------------------------------------------
    input  wire                          start,
    // Where this reduction's A and B start. Two ports because a layer walks
    // many output tiles and each tile's A and B live at unrelated addresses;
    // see l2_loader.
    input  wire [23:0]                   base_a,
    input  wire [23:0]                   base_b,
    output wire                          all_done,

    // ---- abstract L2 -----------------------------------------------------
    output wire [15:0]                   mem_addr,
    output wire [23:0]                   mem_base_a,
    output wire [23:0]                   mem_base_b,
    output wire                          mem_req,
    input  wire                          mem_valid,
    output wire                          mem_ready,
    input  wire signed [8*S*LD_WAYS-1:0] mem_a,
    input  wire signed [8*S*LD_WAYS*N-1:0] mem_b,

    // ---- drain -----------------------------------------------------------
    input  wire                          drain,
    output wire [N-1:0]                  drain_valid,
    output wire [N-1:0]                  drain_done,
    output wire signed [W_ACC*S*N-1:0]   drain_data,

    // ---- what the chain measured ----------------------------------------
    output wire [31:0]                   groups_loaded,
    output wire [31:0]                   starve_cycles,
    output wire [31:0]                   collision_events,
    output wire                          lockstep_error,
    // One pulse when a reduction's last k-block has been consumed. The caller
    // drains, then may pulse `start` again -- `start` is only accepted outside
    // a reduction.
    output wire                          reduce_done,
    // A reduction is in progress (from `start` until `reduce_done`).
    output wire                          busy,
    // Ready for a new `start`.
    output wire                          idle
);

    wire                          ld_en;
    wire [AW-1:0]                 ld_k;
    wire [1:0]                    ld_buf_sel;
    wire signed [8*S*LD_WAYS-1:0] ld_a_data;
    wire signed [8*S*LD_WAYS*N-1:0] ld_b_data;

    wire [7:0]                    ld_kb;
    wire [2:0]                    rd_buf_mask;
    wire [2:0]                    kb_ready;
    wire                          load_done;

    // `streaming` is the feeder's read set, not the array's busy flag. See the
    // header: using `busy` here would let the loader write a buffer the array
    // is about to read, because busy is low while the first block loads.
    wire streaming = (rd_buf_mask != 3'd0);

    // ---- reduction sequencer ----------------------------------------------
    // The array may only start once the FIRST k-block is complete -- not once
    // everything is loaded. Waiting for `load_done` would serialise the whole
    // reduction (load all, then compute) and make triple buffering pointless;
    // it also deadlocks, because the loader's window stops it at N_BUF blocks
    // and `load_done` never arrives.
    //
    // Block 0 lands in buffer 0, so `kb_ready[0]` is exactly "the array may
    // begin".
    //
    // WHY THIS IS A STATE MACHINE AND NOT A FLAG
    // One layer is many output tiles, so this block must run back-to-back
    // reductions. The earlier version was two flags (`armed_q`, `started_q`),
    // and it had a race that only appears on the SECOND reduction: `start` was
    // accepted while `armed_q` was waiting for the first block, so `arr_start`
    // could fire on the PREVIOUS reduction's `first_ready` -- starting the
    // array on stale buffers. Nothing tests that until something issues two
    // reductions, which is exactly what a tile sequencer does.
    //
    // So `start` is only accepted in IDLE. Outside IDLE it is ignored, which is
    // an explicit contract rather than a timing coincidence.
    localparam [1:0] ST_IDLE  = 2'd0,
                     ST_FIRST = 2'd1,   // waiting for k-block 0
                     ST_RUN   = 2'd2,   // array streaming
                     ST_DONE  = 2'd3;   // all_done seen; one pulse

    reg [1:0] st_q;
    reg       reduce_done_q;

    // Only meaningful inside ST_FIRST/ST_RUN; `kb_ready[0]` is high from the
    // previous reduction until the loader clears it, which is why the state
    // machine waits a cycle after `start` before looking at it.
    wire first_ready = kb_ready[0];

    always @(posedge clk) begin
        if (!rst_n) begin
            st_q          <= ST_IDLE;
            reduce_done_q <= 1'b0;
        end else begin
            reduce_done_q <= 1'b0;
            case (st_q)
                ST_IDLE:
                    if (start)
                        st_q <= ST_FIRST;
                ST_FIRST:
                    if (first_ready)
                        st_q <= ST_RUN;
                ST_RUN:
                    if (all_done)
                        st_q <= ST_DONE;
                default: begin             // ST_DONE
                    reduce_done_q <= 1'b1;
                    st_q          <= ST_IDLE;
                end
            endcase
        end
    end

    // One cycle in ST_FIRST. `start` sets ST_FIRST at the end of its own cycle,
    // and the loader clears `kb_ready` in that same cycle, so checking the bit
    // here can only see this reduction's block 0.
    wire arr_start = (st_q == ST_FIRST) && first_ready;

    l2_loader #(
        .S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N(N), .AW(AW),
        .LD_WAYS(LD_WAYS), .MAX_OUT(MAX_OUT)
    ) u_ld (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (start),
        .base_a           (base_a),
        .base_b           (base_b),
        .run_kb           (ld_kb),
        .streaming        (streaming),
        .rd_buf_mask      (rd_buf_mask),
        .load_done        (load_done),
        .mem_addr         (mem_addr),
        .mem_base_a       (mem_base_a),
        .mem_base_b       (mem_base_b),
        .mem_req          (mem_req),
        .mem_valid        (mem_valid),
        .mem_ready        (mem_ready),
        .mem_a            (mem_a),
        .mem_b            (mem_b),
        .ld_en            (ld_en),
        .ld_k             (ld_k),
        .ld_buf_sel       (ld_buf_sel),
        .ld_a_data        (ld_a_data),
        .ld_b_data        (ld_b_data),
        .kb_ready         (kb_ready),
        .collision_events (collision_events),
        .starve_events    (),
        .overflow_events  (),
        .groups_loaded    (groups_loaded)
    );

    multi_array #(
        .S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N(N),
        .W_ACC(W_ACC), .AW(AW), .R_SPLIT(R_SPLIT), .LD_WAYS(LD_WAYS),
        .READY_CHECK(READY_CHECK)
    ) u_arr (
        .clk          (clk),
        .rst_n        (rst_n),
        .ld_en        (ld_en),
        .ld_k         (ld_k),
        .ld_buf_sel   (ld_buf_sel),
        .ld_a_data    (ld_a_data),
        .ld_b_data    (ld_b_data),
        .kb_ready     (kb_ready),
        .ld_kb        (ld_kb),
        .start        (arr_start),
        .busy         (),
        .done         (),
        .all_done     (all_done),
        .drain        (drain),
        .drain_valid  (drain_valid),
        .drain_done   (drain_done),
        .drain_data   (drain_data),
        .lockstep_error(lockstep_error),
        .starve_cycles(starve_cycles),
        .rd_buf_mask  (rd_buf_mask)
    );

    // `ld_kb` is the array's live k-block; the loader needs it as `run_kb`.
    // It is wired through the array's own port rather than duplicated here so
    // there is exactly one source of truth for which block is streaming.
    assign reduce_done = reduce_done_q;
    assign busy        = (st_q != ST_IDLE);
    assign idle        = (st_q == ST_IDLE);

endmodule

`default_nettype wire
