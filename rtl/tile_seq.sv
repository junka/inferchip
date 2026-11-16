`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// tile_seq -- walks a layer's output tiles, one reduction each.
//
// Everything below this block computes ONE (m_tile, n_tile) output tile over
// the whole K. A layer is many such tiles, and until now nothing sequenced
// them: `l2_chain` runs a single reduction per `start`, so the RTL could do
// exactly one tile and the model assumed thousands.
//
// THE ADDRESS GEOMETRY IS THE WHOLE POINT
// A is [M][K], B is [K][N], C is [M][N]. Output tile (mt, nt) needs
//
//     A rows mt*S .. mt*S+S-1, all K   -> byte address mt*S*K*abpv
//     B all K, cols nt*S .. nt*S+S-1   -> byte address nt*S*bbpv
//
// and the reduction runs over k = 0..K, so the two bases are fixed for the
// whole tile and *unrelated to each other*. That is why `l2_loader` takes two
// base ports rather than one: no single number describes both.
//
// WHAT ORDER TILES ARE WALKED IN
// Row-major (mt outer, nt inner). The choice matters for memory, not for
// correctness: with nt inner, consecutive tiles reuse the SAME A rows, so A can
// stay resident in L2 across a whole row of tiles. A is the larger operand at
// decode (activations are re-read for every n_tile) so this is the cheaper
// order. B for nt+1 is different every time either way.
//
// WHAT THIS BLOCK DOES NOT DO
// It does not drain. `l2_chain` exposes `drain` and the caller owns it, because
// where results go (L2 for the next layer, or DRAM for the last) is a decision
// above this level. Sequencing compute and sequencing output are different
// problems and are kept separate.

`default_nettype none

module tile_seq #(
    parameter int S       = 8,      // array side
    parameter int K_BLOCK = 64,
    parameter int N_KB    = 4,
    parameter int N       = 2,      // arrays sharing the N dimension
    parameter int W_ACC   = 32,
    parameter int AW      = 8,
    parameter int R_SPLIT = 1,
    parameter int LD_WAYS = 1,
    parameter int MAX_OUT = 4,
    // Layer shape in elements. M and N are the GEMM's; K is the reduction.
    parameter int M       = 64,
    parameter int NN      = 64,
    parameter int K       = 256,
    // Bytes per element, for addressing. A and B may have different precision
    // (int8 weights, int16 activations is the current design point).
    parameter int ABPV    = 2,
    parameter int BBPV    = 1,
    // ---- memory level ---------------------------------------------------
    // CACHED=0 talks to the abstract `mem_*` port, as every earlier bench did.
    // CACHED=1 puts `l2_cache` between this sequencer and memory.
    //
    // THIS is a parameter where `l2_chain_cached` is a separate module, and the
    // difference is deliberate. `l2_chain` has two genuinely different timing
    // behaviours (stall on a miss versus stall only on latency), so a flag
    // there would make one module mean two things and would leave the existing
    // bench testing a branch instead of a block. Here the sequencer logic is
    // identical either way -- only which child it instantiates changes, and
    // both children present the same ports. Duplicating 300 lines of walk
    // logic to add a cache would guarantee the two copies drift.
    parameter int CACHED  = 0,
    // Cache geometry, used only when CACHED=1.
    parameter int LINES   = 8,
    parameter int QDEPTH  = 4,
    // ---- tile walk order -------------------------------------------------
    // Which dimension is the INNER loop. This is a bandwidth decision, not a
    // correctness one, and it is worth 26x at prefill (see the table below).
    //
    // The inner operand's slice is the one that gets re-read for every outer
    // step. So the inner loop should be the dimension whose PER-TILE SLICE IS
    // SMALLER, which minimises the re-read.
    //
    //   row-major (nt inner): the A slice for one mt is reused across all NT
    //       tiles. A is read M_TILES times total; B is read M_TILES times PER
    //       n-tile, i.e. M_TILES*NT times. Cost  = a_slice + b_slice*M_TILES.
    //   col-major (mt inner): the B slice for one nt is reused across all MT
    //       tiles. B is read once; A is read NT times.
    //       Cost  = b_slice + a_slice*NT.
    //
    // Measured at the design point (S=128, K=5120, N=4096, 28 arrays):
    //
    //   shape         MT  NT   row-major   col-major
    //   decode b1      1   2     10.0 MiB    10.0 MiB
    //   decode b4      1   2     10.0 MiB    10.1 MiB
    //   prefill 1k     8   2     81.2 MiB    12.5 MiB
    //   prefill 4k    32   2    321.2 MiB    12.5 MiB
    //
    // At decode the two are identical, which is why row-major looked right: A
    // is 10 KiB there and B is 20 MiB, so A's 2x redundancy is 0.1% of traffic.
    // At prefill A is 40 MiB and B is 20 MiB, and row-major re-reads B 32x.
    //
    // Prefill is compute-bound on paper but the L2 read it implies is
    // 1,799 B/cycle against a 962 B/cycle supply ceiling -- so it would have
    // been bandwidth-bound in silicon, and the cycle model would not have said
    // so. Col-major needs 70 B/cycle.
    //
    // ORDER: 0 = auto (pick the cheaper from the slice sizes), 1 = n inner,
    // 2 = m inner. Auto is the default so a shape change cannot silently pick
    // the expensive order; the explicit values exist so the bench can prove
    // which one the auto rule selects.
    parameter int ORDER   = 0,
    // FAULT INJECTION. 1 freezes b_base at 0, so every n_tile reads column 0.
    // The tile test MUST fail then; if it passes, it is not checking geometry.
    // Kept as a parameter because a test that cannot fail is not a test, and
    // the only way to know is to make it fail on purpose.
    parameter int FAULT_FREEZE_B = 0
) (
    input  wire                          clk,
    input  wire                          rst_n,

    input  wire                          start,       // begin the layer
    output wire                          layer_done,  // one pulse
    output wire                          busy,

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
    // OWNED BY THIS BLOCK, not the caller. A reduction is only finished once
    // its accumulators have left the array, and the sequencer is the thing that
    // knows when that is. Exposing `drain` to the caller leaves a race: the
    // caller pulses drain, the sequencer launches the next tile in the same
    // cycle, and the drain reads accumulators that are already being cleared.
    //
    // Measured before this was fixed: `inter_tile_cycles` read ZERO, which
    // looked like excellent news and was in fact the tell -- there was no gap
    // at all because the next tile started immediately.
    output wire                          drain,
    output wire [N-1:0]                  drain_valid,
    output wire [N-1:0]                  drain_done,
    output wire signed [W_ACC*S*N-1:0]   drain_data,
    // Results are valid while this is high; the caller samples `drain_data`.
    output wire                          drain_act,

    // ---- what the layer measured ----------------------------------------
    output wire [31:0]                   starve_cycles,
    output wire [31:0]                   collision_events,
    output wire                          lockstep_error,
    // Gaps between one reduction finishing and the next starting. This is the
    // per-tile cost the cycle model does NOT charge for, so it is counted
    // rather than assumed.
    output reg  [31:0]                   inter_tile_cycles,
    output reg  [15:0]                   tiles_done,
    // What the memory level achieved. Zero when CACHED=0.
    output wire [31:0]                   l2_hits,
    output wire [31:0]                   l2_misses,
    output wire [31:0]                   l2_stall_cycles
);

    // ---- tile geometry ----------------------------------------------------
    // Tiles needed. ceil(), because a layer whose M is not a multiple of S
    // still needs a tile -- and that tile's waste is real (model/cycles.py's
    // `edge_cycles` term).
    localparam int M_TILES  = (M + S - 1) / S;
    localparam int NTILES_N = (NN + N * S - 1) / (N * S);
    localparam int TILES    = M_TILES * NTILES_N;

    // Per-tile operand slices, in elements. The inner loop is the one whose
    // slice is smaller, because the inner slice is what gets re-read.
    localparam int A_SLICE  = S * K;        // A rows for one m-tile, all K
    localparam int B_SLICE  = N * S * K;    // B cols for one n-tile, all K
    // Cost of each order in slice-units. Integer arithmetic is fine: the
    // comparison only has to pick a side, and the two formulas differ by
    // (M_TILES-1)*b_slice versus (NTILES_N-1)*a_slice.
    localparam int COST_ROW = A_SLICE + B_SLICE * M_TILES;
    localparam int COST_COL = B_SLICE + A_SLICE * NTILES_N;
    // Resolved once, at elaboration, so the generated logic has no comparator.
    localparam int INNER_IS_N = (ORDER == 1) ? 1 :
                                (ORDER == 2) ? 0 :
                                (COST_ROW <= COST_COL) ? 1 : 0;
    localparam int MTW      = (M_TILES  <= 2) ? 1 : $clog2(M_TILES);
    localparam int NTW      = (NTILES_N <= 2) ? 1 : $clog2(NTILES_N);

    reg [MTW-1:0] mt_q;
    reg [NTW-1:0] nt_q;

    // ---- base addresses, kept in registers -------------------------------
    // Written as `mt * S * K * ABPV` this is a multiplier by a large constant
    // on the address path, and at K=5120, S=128, ABPV=2 the datum is 21 bits
    // wide -- a real multiply, not a shift. Since consecutive tiles differ by a
    // fixed stride, the addresses are accumulated instead: mt advances by
    // S*K*ABPV, nt by N*S*BBPV.
    //
    // This is the same lesson as `tile_sram`'s `% N_BUF`: an expression that
    // looks like arithmetic is a divider/multiplier in hardware. Address
    // generation is where that bites most often.
    localparam int A_STRIDE = S * K * ABPV;
    localparam int B_STRIDE = N * S * BBPV;

    reg [23:0] a_base_q;
    reg [23:0] b_base_q;

    wire [23:0] a_base = a_base_q;
    wire [23:0] b_base = FAULT_FREEZE_B ? 24'd0 : b_base_q;

    // ---- handshake with l2_chain -----------------------------------------
    wire chain_busy;
    wire chain_idle;
    wire chain_done;

    // ---- sequencer state -------------------------------------------------
    // The subtle part is that the tile counters must be ADVANCED BEFORE the
    // next tile starts, not at the same edge. An earlier version started the
    // next tile in the same cycle `chain_done` arrived -- and `mt_q`/`nt_q`
    // update on that edge, so the second tile launched with the FIRST tile's
    // addresses. It reads correct-looking data from the wrong place, which is
    // the failure mode this whole chain is built to make impossible.
    //
    // So `pending` is set when a reduction finishes and cleared only once the
    // next tile has been launched, one full cycle after the counters moved.
    reg pending_q;    // a tile has been counted and may now be launched
    reg running_q;    // the caller asked for a layer and it is not finished
    reg draining_q;    // committed to draining the tile that just finished

    reg [31:0] gap_cnt;

    wire chain_done_any = chain_done;
    // All arrays have finished draining.
    wire drain_all_done = &drain_done;

    always @(posedge clk) begin
        if (!rst_n) begin
            mt_q              <= {MTW{1'b0}};
            nt_q              <= {NTW{1'b0}};
            a_base_q          <= 24'd0;
            b_base_q          <= 24'd0;
            tiles_done        <= 16'd0;
            pending_q         <= 1'b0;
            running_q         <= 1'b0;
            draining_q        <= 1'b0;
            gap_cnt           <= 32'd0;
            inter_tile_cycles <= 32'd0;
        end else begin
            // ---- caller control ---------------------------------------
            if (start && !running_q) begin
                running_q  <= 1'b1;
                mt_q       <= {MTW{1'b0}};
                nt_q       <= {NTW{1'b0}};
                a_base_q   <= 24'd0;
                b_base_q   <= 24'd0;
                tiles_done <= 16'd0;
                pending_q  <= 1'b1;      // tile 0 may launch immediately
                gap_cnt    <= 32'd0;
                inter_tile_cycles <= 32'd0;
            end else if (chain_done_any) begin
                // ---- one tile finished: DRAIN IT, then allow the next ----
                tiles_done    <= tiles_done + 16'd1;
                draining_q <= 1'b1;
                if (tiles_done + 16'd1 == TILES) begin
                    running_q <= 1'b0;   // layer complete
                    pending_q <= 1'b0;
                end else if (INNER_IS_N) begin
                    // ---- n inner: A's slice is reused across the row ----
                    pending_q <= 1'b1;
                    if (nt_q == NTILES_N - 1) begin
                        nt_q     <= {NTW{1'b0}};
                        mt_q     <= mt_q + 1'b1;
                        b_base_q <= 24'd0;                  // wrap to n column 0
                        a_base_q <= a_base_q + A_STRIDE;    // next row of tiles
                    end else begin
                        nt_q     <= nt_q + 1'b1;
                        b_base_q <= b_base_q + B_STRIDE;
                    end
                end else begin
                    // ---- m inner: B's slice is reused across the column ----
                    // Same two counters and the same two strides; only which
                    // one wraps first changes. B stays put for MT tiles, which
                    // is exactly the reuse this order exists to get.
                    pending_q <= 1'b1;
                    if (mt_q == M_TILES - 1) begin
                        mt_q     <= {MTW{1'b0}};
                        nt_q     <= nt_q + 1'b1;
                        a_base_q <= 24'd0;                  // wrap to A row 0
                        b_base_q <= b_base_q + B_STRIDE;    // next column of tiles
                    end else begin
                        mt_q     <= mt_q + 1'b1;
                        a_base_q <= a_base_q + A_STRIDE;
                    end
                end
                // Charge the idle cycles of THIS tile to the gap counter. The
                // drain that follows is counted separately, as it is a real
                // cost the cycle model charges (S cycles per tile).
                inter_tile_cycles <= inter_tile_cycles + gap_cnt;
                gap_cnt <= 32'd0;
            end else if (draining_q && drain_all_done) begin
                // Drained: the next tile may now launch.
                draining_q <= 1'b0;
            end else if (pending_q && chain_idle && !chain_busy && !draining_q) begin
                // ---- a tile launches: counters are stable here ---------
                pending_q <= 1'b0;
            end

            // Overhead = every cycle the sequencer is active but NO reduction
            // is streaming. That is the drain, the launch handshake, and any
            // wait between tiles -- exactly the cost the cycle model does not
            // charge for.
            //
            // The first version of this counter required `!pending_q` too,
            // which is false for the whole drain (`pending_q` is raised the
            // cycle the tile finishes), so it reported ZERO overhead. A
            // measurement that reads zero because its enable is never true is
            // worse than no measurement: it looks like good news.
            if (running_q && !chain_busy && !(chain_done_any))
                gap_cnt <= gap_cnt + 32'd1;
        end
    end

    // One cycle wide, and only when the counters describe the tile being
    // launched. `pending_q` guarantees the counters moved at least one edge
    // earlier.
    // A tile only launches once the previous tile's results are out of the
    // array. `draining_q` is what enforces that; without it the gap measurement
    // reads zero and the drain races the next reduction's accumulator clear.
    wire tile_start = pending_q && chain_idle && !draining_q && !drain_act;

    // Drain is a ONE-CYCLE PULSE, not a level. `acc_drain` restarts its row
    // counter every cycle `drain` is high, so holding it asserted means the
    // walk never advances and `drain_done` never pulses -- the drain hangs
    // forever with rows streaming out.
    //
    // A correct one-cycle pulse is the RISING EDGE of `draining_q`, so it is
    // computed by delaying the state one cycle:
    //
    //     drain = draining_q & ~draining_q_delayed
    //
    // Everything else that looks like a pulse generator failed here, and the
    // failure is always the same shape -- `drain` stays high, `acc_drain`
    // restarts its row counter every cycle, `drain_done` never comes, and the
    // drain hangs with data streaming out. A `q && !q` feedback oscillates; a
    // flag set on entry and cleared on completion never clears, because the
    // completion condition is what the flag prevents.
    reg draining_d;
    always @(posedge clk) begin
        if (!rst_n) draining_d <= 1'b0;
        else        draining_d <= draining_q;
    end

    wire drain_w = draining_q && !draining_d;

    assign drain     = drain_w;
    assign drain_act = |drain_valid;

    assign layer_done = chain_done_any && (tiles_done + 16'd1 == TILES);
    assign busy       = running_q;

    generate
        if (CACHED) begin : G_CACHED
            l2_chain_cached #(
                .S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N(N), .W_ACC(W_ACC),
                .AW(AW), .R_SPLIT(R_SPLIT), .LD_WAYS(LD_WAYS),
                .MAX_OUT(MAX_OUT), .LINES(LINES), .QDEPTH(QDEPTH)
            ) u_chain (
                .clk              (clk),
                .rst_n            (rst_n),
                .start            (tile_start),
                .base_a           (a_base),
                .base_b           (b_base),
                .all_done         (),
                .mem_addr         (mem_addr),
                .mem_base_a       (mem_base_a),
                .mem_base_b       (mem_base_b),
                .mem_req          (mem_req),
                .mem_valid        (mem_valid),
                .mem_ready        (mem_ready),
                .mem_a            (mem_a),
                .mem_b            (mem_b),
                .drain            (drain_w),
                .drain_valid      (drain_valid),
                .drain_done       (drain_done),
                .drain_data       (drain_data),
                .groups_loaded    (),
                .starve_cycles    (starve_cycles),
                .collision_events (collision_events),
                .lockstep_error   (lockstep_error),
                .reduce_done      (chain_done),
                .busy             (chain_busy),
                .idle             (chain_idle),
                .l2_hits          (l2_hits),
                .l2_misses        (l2_misses),
                .l2_stall_cycles  (l2_stall_cycles)
            );
        end else begin : G_PLAIN
            assign l2_hits         = 32'd0;
            assign l2_misses       = 32'd0;
            assign l2_stall_cycles = 32'd0;

            l2_chain #(
                .S(S), .K_BLOCK(K_BLOCK), .N_KB(N_KB), .N(N), .W_ACC(W_ACC),
                .AW(AW), .R_SPLIT(R_SPLIT), .LD_WAYS(LD_WAYS),
                .MAX_OUT(MAX_OUT)
            ) u_chain (
        .clk              (clk),
        .rst_n            (rst_n),
        .start            (tile_start),
        .base_a           (a_base),
        .base_b           (b_base),
        .all_done         (),
        .mem_addr         (mem_addr),
        .mem_base_a       (mem_base_a),
        .mem_base_b       (mem_base_b),
        .mem_req          (mem_req),
        .mem_valid        (mem_valid),
        .mem_ready        (mem_ready),
        .mem_a            (mem_a),
        .mem_b            (mem_b),
        .drain            (drain_w),
        .drain_valid      (drain_valid),
        .drain_done       (drain_done),
        .drain_data       (drain_data),
        .groups_loaded    (),
        .starve_cycles    (starve_cycles),
        .collision_events (collision_events),
        .lockstep_error   (lockstep_error),
                .reduce_done      (chain_done),
                .busy             (chain_busy),
                .idle             (chain_idle)
            );
        end
    endgenerate

endmodule

`default_nettype wire
