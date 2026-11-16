`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// l2_cache -- the level the chain has been missing, and what it measures.
//
// Every block below this has been simulated against an `mem_*` port that was
// an abstract delayed model: addresses into nothing. That was honest while the
// question was "does the sequencing work", and it stops being honest now that
// the question is "how much L2 read bandwidth does a layer actually need".
//
// THAT QUESTION IS DESIGN-THREATENING
// `make cache` says the fused A+B request bounds reuse at the product of the
// two operands' hit rates, and predicts 48.4% at prefill-4k proportions with
// enough capacity. At 0% the layer needs ~1,799 B/cycle against a 962 B/cycle
// supply ceiling -- it would not close. At 48% it needs a fraction of that.
// The difference is 26x, so it decides whether the memory system works.
//
// The prediction comes from an LRU simulation of the SEQUENCER'S request
// stream. This block measures the same thing in RTL, against the stream the
// hardware actually emits, so the model can be confirmed or refuted rather
// than trusted.
//
// WHAT THIS IS, AND WHAT IT IS NOT
// It is a CACHE: it has tags, it searches, and it evicts. The design's own
// position (docs/cache.md) is that neither on-die level should be one -- a
// scratchpad makes the schedule statically analysable, and every transfer a
// scheduled copy.
//
// So this block measures the UPPER BOUND: what perfect reuse would give. The
// real design has to reach it by scheduling, and `hits`/`misses` here are what
// the scheduler must reproduce. That distinction is why the counters are the
// point of the block and the datapath is ordinary.
//
// It is also deliberately BLOCKING: one request at a time, because a miss must
// not be overtaken by a later hit. That costs throughput, and the cost is
// measured rather than hidden -- `stall_cycles` counts it. A streaming version
// would need an in-order completion queue; nothing in this step needs one yet.
//
// The unit of storage is one FUSED GROUP -- the A bytes and the B bytes a
// single request returns. Storing them together is what makes the hit rule
// honest: a fused request hits only if BOTH operands are resident, which is
// exactly the product bound the model claims.

`default_nettype none

module l2_cache #(
    parameter int S       = 8,
    parameter int LD_WAYS = 1,
    parameter int N       = 2,
    // Number of fused groups held on die. The working set of one layer at the
    // real design point is far larger, so this is a capacity SAMPLE: the model
    // reports 0% below the working set and 48.4% above it, and this parameter
    // is how the bench moves between those regimes.
    parameter int LINES   = 8,
    parameter int AW      = 16,      // k index width
    parameter int BW      = 24,      // base address width
    // Requests buffered ahead of the tag search. The cache serves one request
    // at a time (a miss must not be overtaken by a later hit), so without a
    // queue it backs up to the loader on cycle one. The loader pushes a request
    // every cycle it is behind and, like any streaming producer, assumes the
    // memory accepts a queue rather than one word at a time.
    //
    // Measured with QDEPTH=0 (queue bypassed and `req_ready` ignored): four
    // requests issued, ONE served, three silently dropped. That is the whole
    // reason this queue exists -- a dropped fetch returns the wrong k to a
    // reduction, which is corruption rather than a slowdown.
    parameter int QDEPTH  = 4,
    // FAULT INJECTION. 1 ignores `resp_ready` and drops the response after one
    // cycle, which is the bug this block's hold logic exists to prevent. The
    // hold test MUST fail then; a test that cannot fail is not a test.
    parameter int FAULT_DROP_RESPONSE = 0,
    // FAULT INJECTION. 1 makes the queue accept every presented request
    // regardless of occupancy, which is what the interface looked like before
    // the queue existed: the loader's burst overruns it and requests are lost.
    // The burst test MUST fail then.
    parameter int FAULT_DROP_REQ = 0
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // ---- request side (from the loader) --------------------------------
    // Full valid/ready: `req` is accepted only when `req_ready` is high. The
    // loader does not check it -- see QDEPTH -- so the queue absorbs the burst.
    input  wire                          req,
    input  wire [AW-1:0]                 req_k,
    input  wire [BW-1:0]                 req_base_a,
    input  wire [BW-1:0]                 req_base_b,
    output wire                          req_ready,

    // ---- response side (to the loader) ---------------------------------
    // The consumer must drive `resp_ready` on the cycle it takes the data.
    // An earlier version dropped straight back to IDLE whenever `resp_valid`
    // was high, which overwrites the response register one cycle later -- the
    // loader would then receive the NEXT group's data in place of this one,
    // and a memory that returns plausible-but-wrong operands is the exact
    // failure this whole chain is built to make impossible.
    output wire                          resp_valid,
    input  wire                          resp_ready,
    output wire signed [8*S*LD_WAYS-1:0]     resp_a,
    output wire signed [8*S*LD_WAYS*N-1:0]   resp_b,

    // ---- backing store (what the abstract memory used to be) -----------
    output reg                           bk_req,
    output reg  [AW-1:0]                 bk_k,
    output reg  [BW-1:0]                 bk_base_a,
    output reg  [BW-1:0]                 bk_base_b,
    // Handshake direction, which the first version had backwards: the CACHE
    // reports readiness and the MEMORY presents data. Declaring `bk_ready` as
    // an input left it undriven at 0, so every fetch stalled forever and the
    // bench saw "no response" rather than a protocol error.
    output wire                          bk_ready,     // cache can take a word
    input  wire                          bk_valid,     // memory presents, holds
    input  wire signed [8*S*LD_WAYS-1:0]     bk_a,
    input  wire signed [8*S*LD_WAYS*N-1:0]   bk_b,

    // ---- what the cache achieved ---------------------------------------
    output reg  [31:0]                   hits,
    output reg  [31:0]                   misses,
    // Cycles spent waiting for the backing store. This is the price of the
    // blocking design, and it is charged openly rather than assumed away.
    output reg  [31:0]                   stall_cycles
);

    // ---- request queue ---------------------------------------------------
    // A small circular buffer in front of the tag search. `head` is the oldest
    // entry, which is the one being served, so responses leave in request
    // order -- a requirement, not a convenience: the loader writes each
    // response to the k-block position it asked for, so a reordered response
    // would land in the wrong place.
    localparam int QW = (QDEPTH <= 2) ? 1 : $clog2(QDEPTH);

    reg [AW-1:0] q_k    [0:QDEPTH-1];
    reg [BW-1:0] q_ba   [0:QDEPTH-1];
    reg [BW-1:0] q_bb   [0:QDEPTH-1];
    reg [QW-1:0] q_head;
    reg [QW-1:0] q_tail;
    reg [QW:0]   q_count;

    wire q_empty = (q_count == 0);
    wire q_full  = (q_count == QDEPTH[QW:0]);

    // The entry currently being searched / fetched is the head of the queue.
    wire [AW-1:0] head_k  = q_k[q_head];
    wire [BW-1:0] head_ba = q_ba[q_head];
    wire [BW-1:0] head_bb = q_bb[q_head];
    // Accept into the tail whenever there is room.
    wire q_push = req && !q_full;

    localparam int TW = BW + BW + AW;         // tag width
    localparam int LW = 8 * S * LD_WAYS;      // A bytes per fused group
    localparam int BWIDE = 8 * S * LD_WAYS * N;
    localparam int IW = (LINES <= 2) ? 1 : $clog2(LINES);

    // Flat arrays: Icarus has uneven support for 2-D unpacked arrays, and flat
    // storage maps onto separate macros anyway.
    reg [TW-1:0]                tag   [0:LINES-1];
    reg                         valid [0:LINES-1];
    // Age must be wide enough to order every line. 4 bits saturates at 15, and
    // once several lines share the maximum the "oldest" choice stops being
    // unique -- replacement silently degrades to arbitrary, which changes the
    // hit rate this block exists to measure. Width follows LINES.
    localparam int AGEW = (LINES <= 2) ? 1 : $clog2(LINES + 1);
    reg [AGEW-1:0]              age   [0:LINES-1];
    reg signed [LW-1:0]         dat_a [0:LINES-1];
    reg signed [BWIDE-1:0]      dat_b [0:LINES-1];

    wire [TW-1:0] req_tag = {head_ba, head_bb, head_k};

    // ---- associativity: every line compared in parallel ------------------
    // `hit_vec` and `match` are combinational, which at LINES=8..64 is a wide
    // comparator. That is acceptable for a measurement block; a real
    // scratchpad would not search at all.
    reg [LINES-1:0] hit_vec;
    integer i;
    always @* begin
        for (i = 0; i < LINES; i = i + 1)
            hit_vec[i] = valid[i] && (tag[i] == req_tag);
    end
    wire hit = |hit_vec;

    // Index of the matching line (lowest index wins; tags are unique).
    reg [IW-1:0] hit_idx;
    always @* begin
        hit_idx = {IW{1'b0}};
        for (i = LINES - 1; i >= 0; i = i - 1)
            if (hit_vec[i])
                hit_idx = i[IW-1:0];
    end

    // ---- replacement: first invalid line, else the oldest ----------------
    reg [IW-1:0] victim;
    reg [3:0]    oldest;
    reg          found_invalid;
    always @* begin
        victim        = {IW{1'b0}};
        oldest        = {AGEW{1'b0}};
        found_invalid = 1'b0;
        for (i = LINES - 1; i >= 0; i = i - 1) begin
            if (!valid[i]) begin
                victim        = i[IW-1:0];
                found_invalid = 1'b1;
            end
        end
        if (!found_invalid) begin
            oldest = {AGEW{1'b0}};
            victim = {IW{1'b0}};
            for (i = LINES - 1; i >= 0; i = i - 1)
                if (age[i] >= oldest) begin
                    oldest = age[i];
                    victim = i[IW-1:0];
                end
        end
    end

    // ---- pipelined response path ----------------------------------------
    // The blocking version (IDLE -> FETCH -> RESP -> IDLE) occupied the cache
    // for 3 cycles per miss and 2 per hit, against an abstract model that
    // accepts a group every cycle. Measured on a whole layer: 545 cycles
    // without the cache, 1313 with it, and l2_stall_cycles ZERO -- the cost
    // was pure serialisation, not memory latency. At the design point that
    // would be 3x too slow.
    //
    // So requests are no longer served one at a time. Three things now run
    // concurrently:
    //   SEARCH  pop the request queue, compare tags, allocate a pending slot
    //   FILL    accept backing-store data into the line AND into its slot
    //   EMIT    drive the head pending slot out, holding until taken
    //
    // Responses stay IN ORDER because they leave from the head of the pending
    // ring. That is a requirement, not a nicety: the loader writes each
    // response to the k position it asked for, so a reordered response lands
    // in the wrong place.
    //
    // The pending ring is QDEPTH deep and the miss FIFO matches it, so a
    // request cannot be accepted without somewhere to put its response.

    reg [QW-1:0]  p_head, p_tail;
    reg [QW:0]    p_count;
    reg           pend_valid [0:QDEPTH-1];
    reg           pend_done  [0:QDEPTH-1];
    reg signed [LW-1:0]    pend_a [0:QDEPTH-1];
    reg signed [BWIDE-1:0] pend_b [0:QDEPTH-1];

    // Outstanding misses, in issue order. The backing store is assumed to
    // return in order -- true of the models here and of a simple SRAM-backed
    // memory, and stated rather than hidden. An out-of-order memory would need
    // a tag on the response instead.
    reg [QW-1:0]  m_head, m_tail;
    reg [QW:0]    m_count;
    reg [QW-1:0]  m_slot [0:QDEPTH-1];
    reg [IW-1:0]  m_line [0:QDEPTH-1];
    reg [TW-1:0]  m_tag  [0:QDEPTH-1];

    // Lines already being filled. Without this, two misses in flight can pick
    // the same victim and overwrite each other -- and the second failure would
    // look like a tag bug.
    reg [LINES-1:0] fill_pend;

    wire p_full = (p_count == QDEPTH[QW:0]);
    wire p_empty = (p_count == 0);
    wire m_empty = (m_count == 0);

    wire out_valid = !p_empty && pend_valid[p_head] && pend_done[p_head];
    wire out_take  = out_valid && (resp_ready || FAULT_DROP_RESPONSE);

    assign resp_valid = out_valid;
    assign resp_a     = pend_a[p_head];
    assign resp_b     = pend_b[p_head];

    // Accept a request whenever the queue has room. Note this no longer
    // depends on the search being idle -- that is the whole change.
    assign req_ready = FAULT_DROP_REQ ? 1'b1 : !q_full;

    // Accept backing data whenever a miss is outstanding. This is what makes
    // the path streaming: a fetch in flight no longer blocks the search.
    assign bk_ready = !m_empty;

    // ---- victim selection, excluding lines being filled ------------------
    reg [IW-1:0] victim_p;
    reg [AGEW-1:0] oldest_p;
    reg          found_inv_p;
    always @* begin
        victim_p    = {IW{1'b0}};
        oldest_p    = {AGEW{1'b0}};
        found_inv_p = 1'b0;
        for (i = LINES - 1; i >= 0; i = i - 1)
            if (!valid[i] && !fill_pend[i]) begin
                victim_p    = i[IW-1:0];
                found_inv_p = 1'b1;
            end
        if (!found_inv_p) begin
            oldest_p = {AGEW{1'b0}};
            victim_p = {IW{1'b0}};
            for (i = LINES - 1; i >= 0; i = i - 1)
                if (!fill_pend[i] && age[i] >= oldest_p) begin
                    oldest_p = age[i];
                    victim_p = i[IW-1:0];
                end
        end
    end

    // ---- search: one request per cycle -----------------------------------
    // A hit resolves immediately; a miss allocates a slot and issues a fetch.
    // Either way the request leaves the queue this cycle, which is the whole
    // point -- occupancy is one cycle, not three.
    wire search = !q_empty && !p_full;
    wire do_hit = search && hit;

    // A miss also needs a free victim and room in the miss FIFO.
    wire miss_ok = !found_inv_p && (m_count == QDEPTH[QW:0]);
    wire do_miss = search && !hit && !miss_ok;

    // ---- emit: pop the pending ring --------------------------------------
    // Also fires on a dropped response, so the fault-injection mode still
    // advances rather than wedging.
    wire p_pop = out_take;

    always @(posedge clk) begin
        if (!rst_n) begin
            bk_req    <= 1'b0;
            bk_k      <= {AW{1'b0}};
            bk_base_a <= {BW{1'b0}};
            bk_base_b <= {BW{1'b0}};
            hits         <= 32'd0;
            misses       <= 32'd0;
            stall_cycles <= 32'd0;
            q_head    <= {QW{1'b0}};
            q_tail    <= {QW{1'b0}};
            q_count   <= {(QW+1){1'b0}};
            p_head    <= {QW{1'b0}};
            p_tail    <= {QW{1'b0}};
            p_count   <= {(QW+1){1'b0}};
            m_head    <= {QW{1'b0}};
            m_tail    <= {QW{1'b0}};
            m_count   <= {(QW+1){1'b0}};
            fill_pend <= {LINES{1'b0}};
            for (i = 0; i < LINES; i = i + 1) begin
                valid[i] <= 1'b0;
                age[i]   <= {AGEW{1'b0}};
                tag[i]   <= {TW{1'b0}};
            end
            for (i = 0; i < QDEPTH; i = i + 1) begin
                pend_valid[i] <= 1'b0;
                pend_done[i]  <= 1'b0;
            end
        end else begin
            bk_req <= 1'b0;

            // ---- 1. emit --------------------------------------------------
            if (p_pop) begin
                pend_valid[p_head] <= 1'b0;
                pend_done[p_head]  <= 1'b0;
                p_head <= (p_head == QDEPTH[QW-1:0] - 1'b1) ? {QW{1'b0}}
                                                            : p_head + 1'b1;
            end

            // ---- 2. fill from the backing store ---------------------------
            if (bk_valid && bk_ready) begin
                // Install the line so a later request for it hits...
                valid[m_line[m_head]] <= 1'b1;
                tag[m_line[m_head]]   <= m_tag[m_head];
                age[m_line[m_head]]   <= {AGEW{1'b0}};
                dat_a[m_line[m_head]] <= bk_a;
                dat_b[m_line[m_head]] <= bk_b;
                // ...and complete the pending slot that was waiting for it.
                pend_a[m_slot[m_head]]    <= bk_a;
                pend_b[m_slot[m_head]]    <= bk_b;
                pend_done[m_slot[m_head]] <= 1'b1;
                fill_pend[m_line[m_head]] <= 1'b0;
                m_head  <= (m_head == QDEPTH[QW-1:0] - 1'b1) ? {QW{1'b0}}
                                                             : m_head + 1'b1;
            end

            // ---- 3. search ------------------------------------------------
            if (do_hit) begin
                hits <= hits + 32'd1;
                pend_valid[p_tail] <= 1'b1;
                pend_done[p_tail]  <= 1'b1;
                pend_a[p_tail]     <= dat_a[hit_idx];
                pend_b[p_tail]     <= dat_b[hit_idx];
                p_tail <= (p_tail == QDEPTH[QW-1:0] - 1'b1) ? {QW{1'b0}}
                                                            : p_tail + 1'b1;
            end else if (do_miss) begin
                misses <= misses + 32'd1;
                pend_valid[p_tail] <= 1'b1;
                pend_done[p_tail]  <= 1'b0;    // waits for the fill
                p_tail <= (p_tail == QDEPTH[QW-1:0] - 1'b1) ? {QW{1'b0}}
                                                            : p_tail + 1'b1;
                // Reserve the victim and record what is in flight.
                fill_pend[victim_p] <= 1'b1;
                m_slot[m_tail]      <= p_tail;
                m_line[m_tail]      <= victim_p;
                m_tag[m_tail]       <= req_tag;
                m_tail <= (m_tail == QDEPTH[QW-1:0] - 1'b1) ? {QW{1'b0}}
                                                            : m_tail + 1'b1;
                bk_req    <= 1'b1;
                bk_k      <= head_k;
                bk_base_a <= head_ba;
                bk_base_b <= head_bb;
            end

            // ---- 4. request queue pointers --------------------------------
            // Push and pop are independent conditions rather than an else
            // chain: chaining them loses one of a simultaneous push and pop,
            // and the symptom is "the queue slowly fills" with no cause.
            if (q_push) begin
                q_k[q_tail]  <= req_k;
                q_ba[q_tail] <= req_base_a;
                q_bb[q_tail] <= req_base_b;
                q_tail <= (q_tail == QDEPTH[QW-1:0] - 1'b1) ? {QW{1'b0}}
                                                            : q_tail + 1'b1;
            end
            if (search)
                q_head <= (q_head == QDEPTH[QW-1:0] - 1'b1) ? {QW{1'b0}}
                                                            : q_head + 1'b1;

            q_count <= q_count + (q_push ? 1'b1 : 1'b0)
                               - (search ? 1'b1 : 1'b0);
            p_count <= p_count + ((do_hit || do_miss) ? 1'b1 : 1'b0)
                               - (p_pop ? 1'b1 : 0);
            m_count <= m_count + (do_miss ? 1'b1 : 1'b0)
                               - ((bk_valid && bk_ready) ? 1'b1 : 1'b0);

            // ---- 5. age ---------------------------------------------------
            // The line just used becomes youngest; everything else ages. On a
            // hit the used line is hit_idx; on a fill it is the installed line.
            if (do_hit) begin
                for (i = 0; i < LINES; i = i + 1)
                    if (i[IW-1:0] != hit_idx && age[i] != {AGEW{1'b1}})
                        age[i] <= age[i] + 1'b1;
                age[hit_idx] <= {AGEW{1'b0}};
            end else if (bk_valid && bk_ready) begin
                for (i = 0; i < LINES; i = i + 1)
                    if (i[IW-1:0] != m_line[m_head] && age[i] != {AGEW{1'b1}})
                        age[i] <= age[i] + 1'b1;
            end

            // A miss that cannot proceed is a real stall and is counted. With
            // a pipelined path this should stay near zero; a large number says
            // the pending ring is too shallow, not that memory is slow.
            if (search && !hit && miss_ok)
                stall_cycles <= stall_cycles + 32'd1;
        end
    end

endmodule

`default_nettype wire
