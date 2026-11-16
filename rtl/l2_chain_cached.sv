`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// l2_chain_cached -- the chain with a real memory level instead of a model.
//
// `l2_chain` talks to an `mem_*` port that has always been an abstract delayed
// model: addresses into nothing, latency as a testbench parameter. That was
// honest while the question was "does the sequencing work". It stops being
// honest once the question is "how much L2 read bandwidth does a layer need",
// because the answer depends on the hit rate, and nothing in the chain had one.
//
// This wrapper puts `l2_cache` between the loader and external memory. The
// chain is otherwise unchanged; what changes is that its operands now come from
// a level that either has them or does not, and the counters say which.
//
// WHY A WRAPPER AND NOT A PARAMETER
// A `USE_CACHE` flag inside `l2_chain` would make one module mean two things,
// and the timing differs: with a cache the loader stalls on a miss, without one
// it stalls only on latency. Separate tops keep the existing bench testing
// exactly what it tested before, and make the comparison a comparison of runs
// rather than of branches.
//
// THE ONE PIECE OF GLUE THAT MATTERS
// The loader drives `mem_req` as a ONE-CYCLE PULSE. The cache's `req` is
// level-sensitive and is consumed only when `req_ready` is high. Connecting
// them directly loses every request presented while the cache was busy:
//
//     measured on a bare cache: 4 requests issued -> 1 served, 3 dropped
//
// so the pulse is HELD until the cache takes it. That hold is the piece the
// abstract model never needed, and it is why this wrapper exists at all rather
// than being a wire.
//
// THE DEPTH CONTRACT
// The cache queue must be at least as deep as the loader's in-flight bound:
//
//     loader: can_issue only while outstanding < MAX_OUT  -> at most MAX_OUT
//     cache:  a request enters on present, leaves when its response is TAKEN
//
// The same set, so QDEPTH >= MAX_OUT is SUFFICIENT and the loader cannot
// overrun it. Below that, every burst loses (MAX_OUT - QDEPTH) requests
// silently. The defaults happen to match; this module checks the relationship
// instead of relying on the coincidence.

`default_nettype none

module l2_chain_cached #(
    parameter int S       = 8,
    parameter int K_BLOCK = 64,
    parameter int N_KB    = 4,
    parameter int N       = 2,
    parameter int W_ACC   = 32,
    parameter int AW      = 8,
    parameter int R_SPLIT = 1,
    parameter int LD_WAYS = 1,
    parameter int MAX_OUT = 4,
    parameter int LINES   = 8,
    parameter int QDEPTH  = 4
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- control ---------------------------------------------------------
    input  wire                          start,
    input  wire [23:0]                   base_a,
    input  wire [23:0]                   base_b,
    output wire                          all_done,

    // ---- backing store: the only path to memory now ---------------------
    output wire [15:0]                   mem_addr,     // 0..N_KB*K_BLOCK
    output wire [23:0]                   mem_base_a,
    output wire [23:0]                   mem_base_b,
    output wire                          mem_req,
    output wire                          mem_ready,    // the cache can take a word
    input  wire                          mem_valid,    // memory presents, holds
    input  wire signed [8*S*LD_WAYS-1:0] mem_a,
    input  wire signed [8*S*LD_WAYS*N-1:0] mem_b,

    // ---- drain -----------------------------------------------------------
    input  wire                          drain,
    output wire [N-1:0]                  drain_valid,
    output wire [N-1:0]                  drain_done,
    output wire signed [W_ACC*S*N-1:0]   drain_data,

    // ---- chain counters --------------------------------------------------
    output wire [31:0]                   groups_loaded,
    output wire [31:0]                   starve_cycles,
    output wire [31:0]                   collision_events,
    output wire                          lockstep_error,
    output wire                          reduce_done,
    output wire                          busy,
    output wire                          idle,

    // ---- what the memory level achieved ---------------------------------
    output wire [31:0]                   l2_hits,
    output wire [31:0]                   l2_misses,
    output wire [31:0]                   l2_stall_cycles
);

    // ---- the depth contract, checked at elaboration ----------------------
    // A configuration error, not a runtime condition: a shallow queue drops
    // fetches, and a dropped fetch returns the wrong k to a reduction.
    // synthesis translate_off
    initial begin
        if (QDEPTH < MAX_OUT) begin
            $display("l2_chain_cached: QDEPTH=%0d < MAX_OUT=%0d.",
                     QDEPTH, MAX_OUT);
            $display("The loader can issue MAX_OUT requests before any is");
            $display("accepted, so the queue drops %0d per burst. Raise QDEPTH.",
                     MAX_OUT - QDEPTH);
            $finish;
        end
    end
    // synthesis translate_on

    // ---- chain <-> cache -------------------------------------------------
    wire [15:0]                  ch_k;         // k the loader is asking for
    wire [23:0]                  ch_base_a;
    wire [23:0]                  ch_base_b;
    wire                         ch_req;       // one-cycle pulse
    wire                         ch_accept;    // loader takes a response
    wire                         ch_valid;     // cache presents a response
    wire signed [8*S*LD_WAYS-1:0]   ch_a;
    wire signed [8*S*LD_WAYS*N-1:0] ch_b;

    // ---- request hold ----------------------------------------------------
    // Latch the pulse AND its k on the same cycle. Holding the flag while
    // letting `k` float is how a request ends up paired with the next one's
    // index -- the same class of error as the loader's registered `ld_en`.
    reg          hold_q;
    reg  [15:0]  hold_k_q;
    wire         cache_req_ready;

    always @(posedge clk) begin
        if (!rst_n)
            hold_q <= 1'b0;
        else if (ch_req) begin
            hold_q   <= 1'b1;
            hold_k_q <= ch_k;
        end else if (hold_q && cache_req_ready)
            hold_q <= 1'b0;
    end

    l2_cache #(
        .S(S), .LD_WAYS(LD_WAYS), .N(N), .LINES(LINES), .AW(16), .BW(24),
        .QDEPTH(QDEPTH)
    ) u_l2 (
        .clk          (clk),
        .rst_n        (rst_n),
        .req          (hold_q),
        .req_k        (hold_k_q[15:0]),
        .req_base_a   (ch_base_a),
        .req_base_b   (ch_base_b),
        .req_ready    (cache_req_ready),
        .resp_valid   (ch_valid),
        .resp_ready   (ch_accept),
        .resp_a       (ch_a),
        .resp_b       (ch_b),
        .bk_req       (mem_req),
        .bk_k         (mem_addr[15:0]),
        .bk_base_a    (mem_base_a),
        .bk_base_b    (mem_base_b),
        .bk_ready     (mem_ready),
        .bk_valid     (mem_valid),
        .bk_a         (mem_a),
        .bk_b         (mem_b),
        .hits         (l2_hits),
        .misses       (l2_misses),
        .stall_cycles (l2_stall_cycles)
    );

    l2_chain #(
        .S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N(N), .W_ACC(W_ACC), .AW(AW),
        .R_SPLIT(R_SPLIT), .LD_WAYS(LD_WAYS), .MAX_OUT(MAX_OUT)
    ) u_chain (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (start),
        .base_a           (base_a),
        .base_b           (base_b),
        .all_done         (all_done),
        .mem_addr         (ch_k),
        .mem_base_a       (ch_base_a),
        .mem_base_b       (ch_base_b),
        .mem_req          (ch_req),
        .mem_valid        (ch_valid),
        .mem_ready        (ch_accept),
        .mem_a            (ch_a),
        .mem_b            (ch_b),
        .drain            (drain),
        .drain_valid      (drain_valid),
        .drain_done       (drain_done),
        .drain_data       (drain_data),
        .groups_loaded    (groups_loaded),
        .starve_cycles    (starve_cycles),
        .collision_events (collision_events),
        .lockstep_error   (lockstep_error),
        .reduce_done      (reduce_done),
        .busy             (busy),
        .idle             (idle)
    );

endmodule

`default_nettype wire
