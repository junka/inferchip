`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// l2_loader -- the missing link between shared L2 and the arrays.
//
// Until now every testbench drove `ld_en`/`ld_k`/`ld_buf_sel` by hand: one
// cycle per reduction index, from Python or from C++. That is fine for
// verifying a feeder and useless for a chip, because nothing sequenced the
// k-blocks or decided which buffer to fill next.
//
// WHAT THIS BLOCK DOES
// It walks the k-blocks of one reduction and fills the feeder's triple buffer
// one k-block ahead of the stream, never writing the buffer being read.
//
//   streaming k-block i      -> buffer i%N_BUF is READ
//   loader fills k-block i+1 -> buffer (i+1)%N_BUF is WRITTEN
//   buffer (i+2)%N_BUF is full and waiting
//
// TWO PIPELINES, NOT ONE
// The first version issued a request, then waited for its data, then issued
// the next -- two cycles per index group. The feeder consumes one group per
// cycle, so that loader was 2x too slow and the design would have been
// load-bound by its own DMA engine.
//
// Requests and responses are therefore separate streams, decoupled by an
// `outstanding` counter. A request goes out every cycle the loader is behind;
// data is accepted every cycle it arrives. Memory latency is absorbed by the
// counter, not by stalling.
//
// WHY THE BUFFER CHECK IS BY k-BLOCK, NOT BY INDEX
// The feeder reads one k-block at a time, so the loader only has to avoid
// overwriting the *whole* block being read. Checking per index would be
// stricter than necessary and would serialise the two pipelines for no reason.
//
// BUS WIDTH
// At S=128, LD_WAYS=2 and 28 arrays the aggregate is ~7.4 KB/cycle. That is not
// one routeable wire; this block presents one B port per array so a NoC can map
// them however it likes, and it does not pretend the routing is free.

`default_nettype none

module l2_loader #(
    parameter int S       = 8,
    parameter int K_BLOCK = 64,
    parameter int N_KB    = 4,
    parameter int N       = 2,      // arrays to feed
    parameter int N_BUF   = 3,
    parameter int AW      = 8,
    parameter int LD_WAYS = 1,
    parameter int BASE_K  = 0,      // absolute k of this reduction
    parameter int MAX_OUT = 4       // outstanding requests tolerated
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- control ---------------------------------------------------------
    input  wire                          start,       // begin loading a reduction
    input  wire [7:0]                    run_kb,      // k-block being streamed
    input  wire                          streaming,   // feeder active
    output wire                          load_done,   // every k-block written

    // ---- abstract memory -------------------------------------------------
    output reg  [15:0]                   mem_addr,    // absolute k index
    output reg                           mem_req,
    input  wire                          mem_valid,   // one group, in order
    input  wire signed [8*S*LD_WAYS-1:0] mem_a,       // shared activations
    input  wire signed [8*S*LD_WAYS*N-1:0] mem_b,     // per-array weights

    // ---- feeder load port ------------------------------------------------
    output reg                           ld_en,
    output reg  [AW-1:0]                 ld_k,
    output reg  [1:0]                    ld_buf_sel,
    output wire signed [8*S*LD_WAYS-1:0] ld_a_data,
    output wire signed [8*S*LD_WAYS*N-1:0] ld_b_data,

    // ---- observability ---------------------------------------------------
    output reg  [31:0]                   collision_events,
    output reg  [31:0]                   starve_events,
    output reg  [31:0]                   overflow_events,
    output reg  [31:0]                   groups_loaded
);

    localparam int LB  = 8 * S * LD_WAYS;
    localparam int KBW = (K_BLOCK <= 2) ? 1 : $clog2(K_BLOCK);
    localparam int RNW = 4;   // outstanding counter width

    // ---- write pointer (what the loader is filling) ----------------------
    reg [7:0]  wr_kb;        // k-block being written
    reg [15:0] wr_idx;       // index within it
    reg        active;

    // ---- outstanding accounting ------------------------------------------
    reg [RNW-1:0] outstanding;
    reg [15:0]    req_addr;  // absolute k of the next request

    wire [1:0] write_buf = wr_kb % N_BUF;
    wire [1:0] read_buf  = run_kb % N_BUF;

    // Whether the loader may write another group.
    //
    // There is ONE condition, not two. The first version had `room` (a
    // lookahead bound) and `collide` (a buffer-index check) as separate tests,
    // and they could disagree: `room` compared k-block numbers while `collide`
    // compared buffer indices, so a change in the feeder's position could make
    // one true and the other false on the same cycle. Two independently
    // written guards for one invariant is how a safety property ends up with a
    // gap between them.
    //
    // The invariant itself is the buffer index: never write the buffer being
    // read. While the feeder has not started (`!streaming`) there is no reader
    // and every buffer is writable, which is what lets the first blocks load.
    //
    // With N_BUF=3 that permits block i+1 and i+2 to be filled while i is read
    // -- two blocks of lookahead, which is what triple buffering is for. An
    // earlier `ahead < N_BUF-1` allowed only one and left the third buffer
    // permanently unused; with N_KB=3 the loader stalled at wr_kb=2.
    wire       may_write = !streaming || (write_buf != read_buf);
    // Corruption monitor: did an ACTUAL WRITE land on the buffer being read?
    //
    // Three attempts got this wrong, all by comparing different instants:
    //   1. intent (write_buf == read_buf, both live) fired on legal writes
    //      that the guard had blocked
    //   2. w_buf_q vs w_kb_q % N_BUF -- the same expression by construction,
    //      so it could never fire
    //   3. w_buf_q vs the LIVE run_kb -- fired on every legal write, because
    //      the feeder moves between the write and the check
    //
    // The question is about one instant: at the moment of the write, was the
    // target buffer the one being read? So latch the read buffer AT WRITE
    // TIME next to the written buffer, and compare those two.
    reg        w_en_q;
    reg [1:0]  w_buf_q;
    reg [1:0]  w_read_buf_q;

    wire collide = w_en_q && (w_buf_q == w_read_buf_q);

    // ---- what we can do this cycle ---------------------------------------
    wire can_issue  = active && may_write &&
                      (outstanding < MAX_OUT[RNW-1:0]) &&
                      (wr_kb < N_KB) && (req_addr < BASE_K + N_KB * K_BLOCK);
    // `may_write` guards BOTH sides. The first version guarded only the issue
    // side, so a request issued when the buffer was free could return after
    // the feeder had advanced onto it -- and the write landed in the buffer
    // being read. That is the exact corruption this block exists to prevent,
    // and it only appeared at N_KB=4 where the loader runs far enough ahead to
    // hit the wrap.
    //
    // Blocking accept rather than dropping the data is correct: the response
    // is held by `mem_valid` and lands on a later cycle when the buffer frees.
    wire can_accept = mem_valid && (outstanding != 0) && (wr_kb < N_KB) &&
                      may_write;

    assign ld_a_data  = mem_a;
    assign ld_b_data  = mem_b;
    assign load_done  = !active && (wr_kb >= N_KB);

    always @(posedge clk) begin
        if (!rst_n) begin
            wr_kb            <= 8'd0;
            wr_idx           <= 16'd0;
            active           <= 1'b0;
            outstanding      <= {RNW{1'b0}};
            req_addr         <= BASE_K[15:0];
            mem_addr         <= 16'd0;
            mem_req          <= 1'b0;
            ld_en            <= 1'b0;
            ld_k             <= {AW{1'b0}};
            ld_buf_sel       <= 2'd0;
            collision_events <= 32'd0;
            starve_events    <= 32'd0;
            overflow_events  <= 32'd0;
            groups_loaded    <= 32'd0;
        end else begin
            ld_en   <= 1'b0;
            w_en_q  <= 1'b0;
            mem_req <= 1'b0;

            if (start) begin
                wr_kb       <= 8'd0;
                wr_idx      <= 16'd0;
                active      <= 1'b1;
                outstanding <= {RNW{1'b0}};
                req_addr    <= BASE_K[15:0];
            end else if (active) begin
                // ---- issue -------------------------------------------------
                // Both of these can fire on the same cycle, so `outstanding`
                // is computed ONCE from both conditions rather than assigned
                // in two places. Two assignments to the same register is a
                // classic way to lose one of them, and the failure ("the
                // loader runs at half speed") looks like a memory problem.
                if (can_issue) begin
                    mem_req  <= 1'b1;
                    mem_addr <= req_addr;
                    req_addr <= req_addr + LD_WAYS;
                end

                // ---- accept ------------------------------------------------
                if (can_accept) begin
                    ld_en      <= 1'b1;
                    w_en_q     <= 1'b1;
                    w_buf_q      <= write_buf;
                    w_read_buf_q <= streaming ? read_buf : 2'd3;
                    ld_k       <= wr_idx[KBW-1:0];
                    ld_buf_sel <= write_buf;
                    groups_loaded <= groups_loaded + 32'd1;

                    if (wr_idx + LD_WAYS >= K_BLOCK) begin
                        wr_idx <= 16'd0;
                        wr_kb  <= wr_kb + 8'd1;
                    end else begin
                        wr_idx <= wr_idx + LD_WAYS;
                    end
                end

                // Net outstanding: +1 on issue, -1 on accept, both or neither.
                outstanding <= outstanding
                             + (can_issue  ? 1'b1 : 1'b0)
                             - (can_accept ? 1'b1 : 1'b0);

                if (!may_write)
                    starve_events <= starve_events + 32'd1;
                if (collide)
                    collision_events <= collision_events + 32'd1;
                if (mem_valid && outstanding == 0)
                    overflow_events <= overflow_events + 32'd1;

                if (wr_kb >= N_KB && outstanding == 0)
                    active <= 1'b0;
            end
        end
    end

endmodule

`default_nettype wire
