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
    parameter int MAX_OUT = 4       // outstanding requests tolerated
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- control ---------------------------------------------------------
    input  wire                          start,       // begin loading a reduction
    // Where this reduction's A and B start. TWO PORTS, not one, and not
    // parameters.
    //
    // A tile is (m_tile, n_tile) over the whole K, so consecutive tiles differ
    // in their A and B *base addresses*, not in k. A is laid out [M][K] and B
    // as [K][N], so tile (mt, nt) reads A from mt*s*K and B from nt*s -- two
    // unrelated numbers.
    //
    // The upstream version had a single `BASE_K`, and a single abstract
    // `mem_addr` that stood for A and B at once. That is exactly enough for one
    // tile and cannot express a layer at all: there is no address on which
    // tile 0's A and tile 1's B agree.
    //
    // Latched on `start` so a sequencer can change them between reductions
    // without racing the loader.
    input  wire [23:0]                   base_a,
    input  wire [23:0]                   base_b,
    input  wire [7:0]                    run_kb,      // k-block being streamed
    input  wire                          streaming,   // feeder active
    // Bit i set = buffer i is being read by the feeder RIGHT NOW. Comes from
    // tile_sram, because the skew phase is internal to it and the aliasing is
    // exact ((run_kb + N_BUF-1) % N_BUF == (run_kb-1) % N_BUF). Deriving this
    // from run_kb inside the loader is what the previous version did, and it
    // permitted the one write that corrupts the reduction.
    input  wire [2:0]                    rd_buf_mask,
    output wire                          load_done,   // every k-block written

    // ---- abstract memory -------------------------------------------------
    // The reduction index within this tile, plus the two base addresses. What
    // lives at (base_a + k, base_b + k) is the memory's business; the loader's
    // contract is "give me the operand pair for reduction index k of this
    // tile".
    output reg  [15:0]                   mem_addr,    // k within the reduction
    output wire [23:0]                   mem_base_a,
    output wire [23:0]                   mem_base_b,
    output reg                           mem_req,
    input  wire                          mem_valid,   // one group, in order
    // The memory must HOLD `mem_valid` data until this is high. Without it the
    // two sides can disagree about whether a group landed: the loader's
    // `outstanding` counter only decrements on acceptance, so a memory that
    // presented-and-dropped would leak the counter and the chain would hang
    // with no request in flight and no error raised. This is a real valid/
    // ready handshake, not an assumption about relative speeds.
    output wire                          mem_ready,
    input  wire signed [8*S*LD_WAYS-1:0] mem_a,       // shared activations
    input  wire signed [8*S*LD_WAYS*N-1:0] mem_b,     // per-array weights

    // ---- feeder load port ------------------------------------------------
    output wire                          ld_en,
    output wire [AW-1:0]                 ld_k,
    output wire [1:0]                    ld_buf_sel,
    output wire signed [8*S*LD_WAYS-1:0] ld_a_data,
    output wire signed [8*S*LD_WAYS*N-1:0] ld_b_data,

    // ---- buffer readiness to the feeder ----------------------------------
    // One bit per buffer. The feeder may only replay a k-block once this is
    // high; the loader lowers it the cycle it begins overwriting that buffer
    // and raises it when the k-block's last group lands.
    //
    // Without this the whole chain has no back-pressure: a loader that falls
    // behind does not slow the array, it lets the array read a half-filled
    // buffer. That failure is silent, which is why the readiness has to be an
    // explicit contract rather than an assumption about relative speeds.
    output wire [2:0]                    kb_ready,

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
    reg [15:0]    req_addr;  // k of the next request within this reduction
    reg [23:0]    base_a_q;  // latched base addresses for this reduction
    reg [23:0]    base_b_q;

    // `wr_kb % N_BUF` is a modulo of a REGISTER by a non-power-of-two: a real
    // divider, and the same mistake that was once this project's longest path
    // (124 levels against 40 for a whole PE). A 2-bit counter advancing once
    // per k-block produces the identical value with no arithmetic.
    reg  [1:0] wr_buf;                 // buffer the loader is filling
    wire [1:0] write_buf = wr_buf;

    // ---- the guard -------------------------------------------------------
    // The rule is one sentence: **never write a buffer the feeder is reading
    // right now.** Everything else -- lookahead depth, triple buffering, the
    // skew -- is a consequence.
    //
    // Two earlier versions got it wrong, in opposite directions:
    //
    //   v1  may_write = !streaming || (write_buf != read_buf)
    //       Compared buffer INDICES against `run_kb`. But under skew the
    //       feeder reads {run_kb, run_kb-1}, and with N_BUF=3 the loader's
    //       legal target run_kb+2 aliases onto run_kb-1. The guard permitted
    //       exactly the write that corrupts the reduction.
    //
    //   v2  may_write = (wr_kb - run_kb) < N_BUF
    //       Compared k-block NUMBERS, which fixes the alias but still only
    //       knows about `run_kb` -- it cannot see that the skew is mid-drain.
    //       Right for the wrong reason in GEMV, wrong in GEMM.
    //
    // Both were the loader trying to *derive* the feeder's read set from a
    // signal that does not contain it. The feeder exports `rd_buf_mask`
    // instead, so this comparison is against physical truth and not an
    // arithmetic echo of it.
    wire       buf_free = !streaming ||
                          ((rd_buf_mask & (3'd1 << write_buf)) == 3'd0);

    // The lookahead is still bounded by the buffers available: while streaming,
    // `may_write` alone would let the loader march forward forever if the
    // feeder stalled, overwriting blocks it has already produced. `ahead`
    // keeps the loader within the window the feeder can hold.
    //
    // N_BUF blocks, not N_BUF-1: with N_BUF=3 this allows two blocks of
    // lookahead, which is what triple buffering is for. An `ahead < N_BUF-1`
    // version allowed one and left the third buffer permanently unused (with
    // N_KB=3 the loader stalled at wr_kb=2).
    // The bound is on DISTANCE, and the two cases are measured differently.
    //
    //   steady state (`streaming`): at most N_BUF blocks ahead of the block
    //       being streamed. Physical capacity -- a block N_BUF ahead aliases
    //       onto the reader's own buffer.
    //
    //   initial fill (`!streaming`): at most N_BUF blocks from the START OF
    //       THIS REDUCTION, i.e. `wr_kb < N_BUF`. NOT `wr_kb - run_kb`.
    //
    // The second case has to be written that way because `run_kb` is the
    // feeder's live k-block counter and it is NOT reset by `start` -- it still
    // holds the previous reduction's final value until the array begins
    // streaming. Using the distance then computes `0 - N_KB` and, in 9-bit
    // unsigned arithmetic, underflows to ~500: the loader concludes it is a
    // mile behind, `in_window` is false forever, and every reduction after the
    // first deadlocks with `active` high and no request issued.
    //
    // That bug is invisible with one reduction per reset, which is why the
    // single-tile chain bench never saw it.
    //
    // Two earlier versions got OTHER parts of this wrong, recorded because the
    // same ground keeps being re-covered:
    //   `!streaming ||` exemption  -> unbounded fill, silently overwrote blocks
    //                                it had already reported ready
    //   `!streaming ? wr_kb < N_KB` -> tried to fill everything before starting;
    //                                impossible when N_KB > N_BUF, and it
    //                                overwrote buffer 0 with block N_BUF
    wire [8:0] ahead     = {1'b0, wr_kb} - {1'b0, run_kb};
    wire       in_window = streaming ? (ahead < N_BUF)
                                     : (wr_kb < N_BUF[7:0]);

    wire       may_write = buf_free && in_window;
    // Corruption monitor: did an ACTUAL WRITE land on a buffer being read?
    //
    // Three attempts got this wrong by comparing different instants:
    //   1. intent (write_buf == read_buf, both live) fired on legal writes
    //      that the guard had blocked
    //   2. w_buf_q vs w_kb_q % N_BUF -- the same expression by construction,
    //      so it could never fire
    //   3. w_buf_q vs the LIVE run_kb -- fired on every legal write, because
    //      the feeder moves between the write and the check
    //
    // The question is about one instant: at the moment of the write, was the
    // target buffer one the feeder was reading? So latch the feeder's read
    // mask AT WRITE TIME alongside the buffer being written.
    //
    // This monitor is deliberately independent of the guard's expression: the
    // guard decides whether to write, the monitor asks whether the write that
    // actually happened was legal. If both used the same arithmetic, a wrongly
    // written guard would also produce a wrongly written monitor and the
    // counter would stay at zero forever -- which is exactly what attempt 2
    // did.
    reg        w_en_q;
    reg [1:0]  w_buf_q;
    reg [2:0]  w_mask_q;

    wire collide = w_en_q && w_mask_q[w_buf_q];

    // ---- what we can do this cycle ---------------------------------------
    wire can_issue  = active && may_write &&
                      (outstanding < MAX_OUT[RNW-1:0]) &&
                      (wr_kb < N_KB) &&
                      (req_addr < N_KB * K_BLOCK);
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

    // ---- readiness reporting ---------------------------------------------
    // One bit per buffer, raised when a k-block's LAST group lands and lowered
    // when the loader starts refilling that buffer. This is what closes the
    // loop: the feeder will not advance past a buffer until it is complete, so
    // a loader that falls behind becomes a stall (visible, countable) instead
    // of a silently truncated reduction.
    //
    // Note the bit must drop on the START of the next write into that buffer,
    // not at the start of the k-block in general: the buffer is only unsafe
    // once data is actually being overwritten.
    reg [2:0] kb_ready_r;
    assign kb_ready = kb_ready_r;

    wire first_grp = (wr_idx == 16'd0);
    wire last_grp  = (wr_idx + LD_WAYS >= K_BLOCK);

    assign mem_ready   = can_accept;
    assign mem_base_a  = base_a_q;
    assign mem_base_b  = base_b_q;

    // ---- the write is COMBINATIONAL, in the handshake cycle ---------------
    // `ld_en`, `ld_k`/`ld_buf_sel` and `ld_a_data`/`ld_b_data` must describe
    // the SAME group on the SAME cycle, and that cycle is the handshake.
    //
    // Registering all four "so they move together" was tried and cost half the
    // bandwidth -- measured 0.49 groups/cycle -- because a captured group is a
    // cycle behind the handshake, so the next one cannot be accepted until the
    // capture drains. It appeared to fix an index/data skew that turned out to
    // live in the testbench model (it sampled the handshake one cycle late), so
    // the fix bought a harness bug at a real throughput price.
    //
    // Everything needed is already stable in the handshake cycle: `wr_idx` is
    // the write position, `write_buf` the buffer, and `mem_a`/`mem_b` the
    // payload the memory drives while `mem_valid` is high.
    assign ld_en      = can_accept;
    assign ld_k       = wr_idx[KBW-1:0];
    assign ld_buf_sel = write_buf;
    assign ld_a_data  = mem_a;
    assign ld_b_data  = mem_b;
    assign load_done  = !active && (wr_kb >= N_KB);

    always @(posedge clk) begin
        if (!rst_n) begin
            wr_kb            <= 8'd0;
            wr_idx           <= 16'd0;
            wr_buf           <= 2'd0;
            active           <= 1'b0;
            outstanding      <= {RNW{1'b0}};
            req_addr         <= 16'd0;
            base_a_q         <= 24'd0;
            base_b_q         <= 24'd0;
            mem_addr         <= 16'd0;
            mem_req          <= 1'b0;
            collision_events <= 32'd0;
            starve_events    <= 32'd0;
            kb_ready_r       <= 3'd0;
            overflow_events  <= 32'd0;
            groups_loaded    <= 32'd0;
        end else begin
            w_en_q     <= 1'b0;
            mem_req    <= 1'b0;

            if (start) begin
                wr_kb       <= 8'd0;
                wr_idx      <= 16'd0;
                wr_buf      <= 2'd0;
                active      <= 1'b1;
                outstanding <= {RNW{1'b0}};
                req_addr    <= 16'd0;
                base_a_q    <= base_a;
                base_b_q    <= base_b;
                kb_ready_r  <= 3'd0;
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
                // `ld_en` must assert on the SAME cycle as `mem_ready`, and the
                // data must be the same cycle's `mem_a`/`mem_b`.
                //
                // The first version registered `ld_en` (so it rose one cycle
                // AFTER acceptance) while `ld_a_data`/`ld_b_data` were the live
                // `mem_a`/`mem_b`. With a fast memory that looked correct:
                // every cycle brought fresh data, so a one-cycle-late write
                // still landed a plausible value. With a slow memory, which
                // holds the same response across a stalled cycle, the array
                // received the SAME group twice and the reduction silently
                // dropped a k -- measured as `ld_k` running 0,1,2,3... while
                // the data went 1,1,2,2,3,3...
                //
                // So `ld_en` is combinational now. There is no state that needs
                // a cycle to settle: the write target comes from `wr_idx`, which
                // is stable throughout the cycle the group is accepted.
                if (can_accept) begin
                    w_en_q   <= 1'b1;
                    w_buf_q  <= write_buf;
                    w_mask_q <= rd_buf_mask;
                    groups_loaded <= groups_loaded + 32'd1;

                    // `last_grp` wins over `first_grp`: a k-block that fits in
                    // one group would otherwise clear its own ready bit.
                    if (last_grp)
                        kb_ready_r[write_buf] <= 1'b1;
                    else if (first_grp)
                        kb_ready_r[write_buf] <= 1'b0;

                    if (wr_idx + LD_WAYS >= K_BLOCK) begin
                        wr_idx <= 16'd0;
                        wr_kb  <= wr_kb + 8'd1;
                        wr_buf <= (wr_buf == N_BUF[1:0] - 2'd1) ? 2'd0
                                                                : wr_buf + 2'd1;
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
