`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// tile_sram -- N_BUF-buffered operand feeder for gapless reduction streaming.
//
// Design goal: a *continuous* reduction. Consecutive K-blocks flow into the
// array with no drain between them, so reducing over N_KB k-blocks costs
//
//     N_KB * K_BLOCK + 2*S - 1      cycles
//
// instead of N_KB * (K_BLOCK + 2*S - 1). At S=128, K_BLOCK=256, N_KB=20 that
// is 1.90x. This is the whole point of the block.
//
// WHY N_BUF = 3, not 2:
//   Row/column i of the array is skewed by i cycles, so a buffer's last useful
//   read happens S-1 cycles after the next k-block has begun. The fill window
//   for k-block j therefore becomes
//
//       window = 2*K_BLOCK - S + 1
//
//   At S=128, K_BLOCK=256 that is 385 cycles against a 256-cycle fill: fits.
//   With N_BUF=2 the window collapses to K_BLOCK - S + 1 = 129 < 256: it does
//   NOT fit, and the stream stalls. Two buffers suffice only when K_BLOCK >> S.
//
// Skew is done by address, not delay. The counter runs forward over the whole
// reduction; bank i reads global index (g - i), whose buffer is
// ((g-i)/K_BLOCK) mod N_BUF and whose in-buffer address is (g-i) mod K_BLOCK.
// The wrap falls out of the arithmetic -- no shifting, no per-bank delay lines.
//
// `clear` is NOT generated here. The array is cleared once at the start of the
// reduction by its owner; because mac_pe loads on clear_in and adds otherwise,
// every subsequent k-block simply keeps accumulating.

`default_nettype none

module tile_sram #(
    parameter int S       = 8,     // array side
    parameter int K_BLOCK = 64,    // reduction depth per buffer
    parameter int N_KB    = 1,     // k-blocks in this reduction
    parameter int N_BUF   = 3,     // buffers; must satisfy 2*KB-S+1 >= KB for gapless
    parameter int AW      = 8,
    // Memory bandwidth model. DEMAND_BYTES is what the array wants per step
    // (S activation bytes + S weight bytes, scaled by precision); PORT_BYTES is
    // what one clock can deliver. When demand exceeds the port, each array step
    // spans more than one clock and the extra clocks are real stall.
    parameter int DEMAND_BYTES = 0,   // 0 = unlimited (previous behaviour)
    parameter int PORT_BYTES   = 64,
    // ---- GEMV mode -------------------------------------------------------
    // Split the reduction across R_SPLIT segments, one per array row. Each
    // segment walks its own contiguous chunk of k, so all R run in parallel
    // and the array's idle rows do real work. R_SPLIT=1 is the classic
    // skewed reduction and leaves every existing port and timing unchanged.
    //
    // This is NOT a wider version of the skew path. In GEMM mode the skew is
    // what aligns A with B across the diagonal; in GEMV mode there is no
    // diagonal to align -- m=1, so A is one scalar broadcast across the whole
    // row, and the only thing that differs between segments is which k they
    // are reading. So the addressing is a plain offset, not a skew.
    parameter int R_SPLIT      = 1,
    // ---- load width -----------------------------------------------------
    // How many reduction indices one load cycle covers. LD_WAYS=1 is the
    // original port (one k per clock). LD_WAYS=2 halves the fill time, which
    // is what the R=2 split needs: the array consumes a k-block every
    // K_BLOCK/2 cycles, so a loader that still takes K_BLOCK cycles cannot
    // keep up and the split's gain is capped by memory rather than compute.
    //
    // The extra indices are consecutive: LD_WAYS=2 means ld_k and ld_k+1 land
    // in the same cycle. Data arrives packed, so the A/B ports are LD_WAYS
    // times wider. With LD_WAYS=1 every port width is unchanged.
    parameter int LD_WAYS      = 1,
    // ---- load back-pressure ---------------------------------------------
    // Every earlier version of this block assumed the host always keeps up:
    // there was no way for a buffer to be "not loaded yet". Standalone that is
    // harmless, because the testbench fills the buffers before starting. In a
    // real chain the loader is a separate block with its own memory latency,
    // and without this input a loader that falls behind does not slow the
    // array down -- it lets the array read a half-filled buffer and produce a
    // plausible wrong number.
    //
    // READY_CHECK=0 keeps the old behaviour bit-for-bit (every buffer assumed
    // ready), so no existing bench or parameterisation changes.
    parameter int READY_CHECK  = 0,
    // ---- element width ---------------------------------------------------
    // Bits per stored operand element. 8 is the int8 datapath and is the
    // default, so every existing instantiation is bit-identical.
    //
    // DATA_W=4 is the FP4 e2m1 code (sign in bit 3). The storage was already
    // word-addressed (WORD_W = 8*LD_WAYS), so the only thing this parameter
    // changes is that a word holds 2*LD_WAYS codes instead of LD_WAYS bytes.
    //
    // docs/fp4-datapath.md §4g measured that this costs NOTHING: a 4-bit lane
    // select synthesises to the same 4 levels of logic as an 8-bit one, because
    // extracting a nibble is wiring rather than arithmetic. It halves the
    // buffer and, at a fixed port width, doubles LD_WAYS for free.
    parameter int DATA_W      = 8
) (
    input  wire                  clk,
    input  wire                  rst_n,

    // ---- wide load port: LD_WAYS * S elements per cycle -------------------
    // `ld_k` is the FIRST reduction index of this cycle; the remaining
    // LD_WAYS-1 indices follow consecutively and arrive in the higher element
    // lanes of each port: lane (w*S + i) carries index ld_k+w for bank i.
    input  wire                  ld_en,
    input  wire [AW-1:0]         ld_k,        // first index within the k-block
    input  wire [DATA_W*S*LD_WAYS-1:0] ld_a_data,  // A[0..S-1][k+w]
    input  wire [DATA_W*S*LD_WAYS-1:0] ld_b_data,  // B[k+w][0..S-1]
    input  wire [1:0]            ld_buf_sel,  // buffer to write
    // One bit per buffer: that buffer holds a COMPLETE k-block. Ignored unless
    // READY_CHECK=1. The loader raises a bit when it finishes a k-block and
    // lowers it when it starts overwriting that buffer.
    input  wire [2:0]            kb_ready,

    // ---- run control ------------------------------------------------------
    input  wire                  start,
    output wire                  active,      // reduction in progress
    // One array step may proceed this clock. Under a bandwidth limit this is
    // low on stalled clocks, so the array must NOT shift on those -- shifting
    // without new operands corrupts the systolic wavefront.
    output wire                  step_en,
    output wire [1:0]            run_buf,     // buffer currently streaming
    output wire [7:0]            run_kb,      // k-block currently streaming
    output reg  [15:0]           t_cycle,     // supplied steps since start

    // ---- skewed operands to the array ------------------------------------
    // A: one element per array row (R_SPLIT of them carry data in GEMV mode).
    // B: R_SPLIT segments of S columns each. With DATA_W=8, R_SPLIT=1 this is
    //    8*S, so the port width is unchanged for every existing user.
    // Raw codes, one DATA_W lane per row/column, declared `signed` to match
    // mac_pe / a_broadcast and keep every existing connection bit-identical.
    //
    // NOTE FOR THE FP4 USER: e2m1 is sign-MAGNITUDE, so this lane holds
    // (sign, magnitude) pairs, not two's complement. Code 1000 is -0.0, not -8
    // -- fp4_pe's decode table gives zero for it. Nothing in this block does
    // arithmetic on the lane, so the distinction costs nothing here, but
    // anything downstream that treated an output as an integer would be wrong.
    output wire signed [DATA_W*S-1:0]         a_out_packed,
    output wire signed [DATA_W*S*R_SPLIT-1:0] b_out_packed,

    // ---- bandwidth counters (for measurement, not for control) -----------
    output wire [31:0]           sram_steps,
    output wire [31:0]           sram_stalls,
    output wire [3:0]            sram_ratio,
    // Which buffers the CURRENT step reads, one bit per buffer. In GEMM the
    // skew makes some rows read the previous buffer, so this is usually a
    // two-hot value; in GEMV it is one-hot.
    //
    // A loader cannot derive this from `run_kb` alone -- the skew phase is
    // internal state -- and getting it wrong means overwriting data the array
    // is about to consume. So the feeder reports it instead of letting the
    // loader guess.
    output wire [2:0]            rd_buf_mask,
    // Steps blocked because a buffer was not yet complete. Distinct from
    // sram_stalls (bandwidth): this one means the LOADER fell behind, and no
    // amount of port widening fixes it. Before READY_CHECK existed there was
    // no such signal, so a load-starved reduction was indistinguishable from a
    // fast one -- it just returned wrong numbers.
    output wire [31:0]           starve_cycles
);

    localparam int DEPTH = S * K_BLOCK;
    localparam [1:0] NB  = N_BUF[1:0];   // declared early: buf_prv needs it
    localparam int KW    = (K_BLOCK <= 2) ? 1 : $clog2(K_BLOCK);
    // Steps the reduction runs for. GEMM walks the whole K because the rows are
    // skewed by j and each row sees a delayed copy of the same stream. GEMV
    // splits k across R segments, so each segment only walks K/R steps -- the
    // run is R times shorter, which is the entire point of the split.
    localparam int TOTAL = (N_KB * K_BLOCK) / R_SPLIT + 2 * S - 1;
    // Width of one segment's k range, rounded up. K_BLOCK is a multiple of
    // R_SPLIT in every configuration we build, so this is exact.
    localparam int SEG = (K_BLOCK + R_SPLIT - 1) / R_SPLIT;

    // Storage is WORD-wide: one word holds LD_WAYS consecutive k for one bank.
    //
    // The alternative -- byte-wide cells with LD_WAYS write ports -- costs one
    // 2:1 mux per stored BIT, because each bit must choose between its ports.
    // Measured on an isolated 64x8 bank: 1,016 muxes for two write ports
    // versus 504 for one write port into 16-bit words, same 512 registers.
    //
    // Wide words move that cost from the bit array (S*K_BLOCK bits) to the
    // read path (S byte-muxes). At S=128, K_BLOCK=256 that is 128 muxes
    // against 196,608 stored bits -- a rounding error either way.
    localparam int WORD_W = DATA_W * LD_WAYS;
    // Byte position inside a word is `addr & (LD_WAYS-1)` and the word index is
    // `addr >> SHIFT`. Written this way rather than with a conditional
    // part-select so LD_WAYS=1 degenerates cleanly: the mask becomes 0 (byte 0
    // always) and the shift becomes 0 (word == addr).
    localparam int SHIFT  = (LD_WAYS <= 1) ? 0 : $clog2(LD_WAYS);
    localparam int WDEPTH = (K_BLOCK + LD_WAYS - 1) / LD_WAYS;
    localparam int WW     = (WDEPTH <= 2) ? 1 : $clog2(WDEPTH);

    // Three flat arrays per operand: Icarus crashes on 2-D unpacked arrays, and
    // flat arrays also map directly onto separate physical macros.
    reg signed [WORD_W-1:0] a_m0 [0:S*WDEPTH-1];
    reg signed [WORD_W-1:0] a_m1 [0:S*WDEPTH-1];
    reg signed [WORD_W-1:0] a_m2 [0:S*WDEPTH-1];
    reg signed [WORD_W-1:0] b_m0 [0:S*WDEPTH-1];
    reg signed [WORD_W-1:0] b_m1 [0:S*WDEPTH-1];
    reg signed [WORD_W-1:0] b_m2 [0:S*WDEPTH-1];

    // ---- wide load into the selected buffer -------------------------------
    // Nested generate loops, NOT a flat loop over S*LD_WAYS lanes. The bank
    // index must be an elaboration constant: writing it as `i % S` in a flat
    // loop makes the synthesizer put a mux on every bank address and
    // write-enable, which doubled the MUX count (98k -> 197k at K_BLOCK=256)
    // for a feature that adds no logic at all.
    //
    // Lane layout: byte (w*S + bank) carries index ld_k+w for that bank, so
    // LD_WAYS=1 degenerates to the original one-index-per-cycle port with
    // identical wiring.
    // Lane layout: byte (w*S + bank) carries index ld_k+w for that bank.
    // LD_WAYS=1 degenerates to the original one-index-per-cycle port.
    //
    // `ld_k` is the FIRST index of the group, so a group must start on a word
    // boundary: ld_k must be a multiple of LD_WAYS. That is how the loader
    // drives it, and it is asserted in the testbench rather than silently
    // assumed -- an unaligned ld_k here would split a word across two writes.
    // Lane layout: byte (w*S + bank) carries index ld_k+w for that bank, so
    // bank `bank` word w lives at bits [8*(w*S+bank) +: 8]. LD_WAYS=1
    // degenerates to the original one-index-per-cycle port.
    //
    // `ld_k` is the FIRST index of the group and must be word-aligned (a
    // multiple of LD_WAYS). The loader drives it that way; the testbench
    // asserts it rather than assuming, since an unaligned ld_k would split a
    // word across two writes and silently drop half the data.
    genvar bank, w;
    generate
        for (bank = 0; bank < S; bank = bank + 1) begin : G_LOAD_BANK
            wire [WORD_W-1:0] aw;
            wire [WORD_W-1:0] bw;
            for (w = 0; w < LD_WAYS; w = w + 1) begin : G_PACK
                assign aw[DATA_W*w +: DATA_W] =
                    ld_a_data[DATA_W*(w*S + bank) +: DATA_W];
                assign bw[DATA_W*w +: DATA_W] =
                    ld_b_data[DATA_W*(w*S + bank) +: DATA_W];
            end
            wire [WW-1:0] wa = ld_k[KW-1:0] >> $clog2(LD_WAYS);
            always @(posedge clk) begin
                if (ld_en) begin
                    case (ld_buf_sel)
                        2'd0: begin
                            a_m0[bank * WDEPTH + wa] <= aw;
                            b_m0[bank * WDEPTH + wa] <= bw;
                        end
                        2'd1: begin
                            a_m1[bank * WDEPTH + wa] <= aw;
                            b_m1[bank * WDEPTH + wa] <= bw;
                        end
                        default: begin
                            a_m2[bank * WDEPTH + wa] <= aw;
                            b_m2[bank * WDEPTH + wa] <= bw;
                        end
                    endcase
                end
            end
        end
    endgenerate

    // ---- memory bandwidth -------------------------------------------------
    // A rate-limited port in front of the banks. With DEMAND_BYTES = 0 the port
    // is bypassed and behaviour is exactly as before; otherwise each array step
    // that cannot be supplied in one clock stalls, and `t_cycle` -- which drives
    // the skew -- simply does not advance. This is what turns `sram_stall` from
    // a term that is zero by construction into a measured quantity.
    wire port_ready;
    wire port_stalled;
    wire [3:0] port_ratio;
    wire step_wants = running;

    // ---- addressing counters ---------------------------------------------
    // These used to be computed from t_cycle as `gk / K_BLOCK` and
    // `(gk / K_BLOCK) % N_BUF`. With N_BUF = 3 the modulo is a *variable
    // divisor*, so Yosys emits a real divider: measured at 124 levels of logic,
    // against 40 for the whole PE. That divider -- not the array -- is the
    // longest path in the design, and at 1.5 GHz it does not close.
    //
    // The values it produced are just counters. A KW-bit in-block address, an
    // 8-bit k-block index and a 2-bit buffer index advance in lockstep with
    // t_cycle, which is exact because gk increases by one per supplied step and
    // none is ever skipped.
    reg [7:0]    kb_idx;
    reg [1:0]    buf_idx;
    reg [KW-1:0] addr_idx;

    localparam [KW-1:0]    KB_LAST = K_BLOCK - 1;
    // GEMV counts within a segment, not the whole block: row j reads
    // addr_idx + j*SEG, so addr_idx only needs to reach SEG-1. Getting this
    // wrong (leaving the counter at K_BLOCK) makes row j read past its own
    // chunk and into the next k-block's data -- found in simulation as row 1
    // returning k=96 where k=32 was expected.
    localparam [KW-1:0]    ADDR_LAST = (R_SPLIT == 1) ? KB_LAST : (SEG - 1);

    // ---- buffer readiness -------------------------------------------------
    // These two derived addresses are declared here, above their first use:
    // with `default_nettype none` an identifier must be declared before the
    // continuous assignment that reads it, and readability matters too -- the
    // readiness rule is about the CURRENT buffer and the PREVIOUS one.
    wire [15:0] gk      = t_cycle;   // global reduction index
    wire [1:0]  buf_prv = (buf_idx == 2'd0) ? NB - 2'd1 : buf_idx - 2'd1;

    // A buffer is READ by this step in two cases, and missing either one is a
    // silent corruption rather than a stall:
    //   * every row reads the current buffer (`buf_idx`), and
    //   * in GEMM the skew means rows j > addr_idx read the PREVIOUS buffer.
    //
    // The second case is why the condition cannot just be "is the buffer I am
    // streaming loaded". At the end of a k-block, S-1 rows are still pulling
    // from `buf_prv`, so a loader that starts refilling it one cycle early
    // overwrites data the array is about to consume.
    //
    // `needs_prv` is written precisely rather than conservatively: requiring
    // `buf_prv` before any row reads it would deadlock at gk=0, where buf_prv
    // points at a buffer that has not been loaded and never will be.
    //
    // This is also exported as `rd_buf_mask`. A loader CANNOT work this out
    // from `run_kb`: the skew phase is internal, and the aliasing is exact --
    // with N_BUF=3, (run_kb+2) % 3 == (run_kb-1) % 3. A loader allowed two
    // blocks of lookahead therefore targets precisely the buffer the skew is
    // still draining. The information has to come from here.
    // Scaled by R_SPLIT: in GEMV mode the array walks N_KB*K_BLOCK/R_SPLIT
    // steps, because each step consumes R_SPLIT reduction indices across the
    // segments. Checking against the UNSCALED total kept `needs_cur` true
    // through the whole 2S-1 drain tail, where kb_idx has already run past
    // N_KB-1 and names a k-block that does not exist.
    //
    // The consequence was a hang, not a wrong number, and only on a chain:
    // the phantom block is never `kb_ready`, the mask filters it out as
    // "nothing to protect", the feeder waits for data that will never be
    // loaded, and the reduction stops with `active` high. Standalone GEMV
    // benches never saw it because they never apply back-pressure.
    //
    // At R_SPLIT=1 the two expressions are identical, so every existing
    // configuration is unchanged.
    wire needs_cur = (gk < (N_KB * K_BLOCK) / R_SPLIT);
    wire needs_prv = (R_SPLIT == 1) &&
                     (addr_idx < S - 1) &&
                     (gk > addr_idx) &&
                     (gk < N_KB * K_BLOCK + S - 1);

    // One-hot (or, under skew, two-hot) read mask. Bits above N_BUF-1 are
    // masked off so the loader can use this directly whatever N_BUF is.
    // Qualified by `running`. Before the array starts, buf_idx is 0 and
    // needs_cur is true, so an unqualified mask would claim buffer 0 is being
    // read while nothing is running -- and the loader could then never write
    // its own first block. That deadlock is invisible in the block's own bench
    // (which does not use the mask) and appears only once the loop closes.
    // The mask must be qualified by `kb_ready`, and this is the subtle part.
    // A buffer that is NOT ready has no complete data, so there is nothing to
    // protect in it -- and claiming otherwise deadlocks the chain:
    //
    //     feeder wants buffer 1, it is not loaded, so it stalls
    //     mask says "buffer 1 is being read"
    //     loader may not write buffer 1
    //     buffer 1 never becomes ready
    //
    // Each side was individually correct and the pair livelocked. The
    // distinction the mask expresses is "contains data being consumed", not
    // "is the buffer I would like to read". A ready buffer being drained by
    // the skew tail stays protected, which is what actually matters.
    wire [2:0] want_mask = ({3{running}} &
                            ((needs_cur ? (3'd1 << buf_idx) : 3'd0) |
                             (needs_prv ? (3'd1 << buf_prv) : 3'd0)));
    wire [2:0] nb_mask   = (N_BUF >= 3) ? 3'b111 :
                           (N_BUF == 2) ? 3'b011 : 3'b001;

    // Exported to the loader: data at risk.
    assign rd_buf_mask = want_mask & kb_ready & nb_mask;

    // Readiness is a DIFFERENT question and must use the UNQUALIFIED mask:
    // "which buffers would this step read" vs "which of those are loaded".
    //
    // Using rd_buf_mask here was a real bug worth recording. Because the mask
    // has `kb_ready` factored out, testing `rd_buf_mask & ~kb_ready` is
    // identically zero -- so the readiness check silently became a constant
    // "ready" and the array ran the whole reduction over unloaded buffers.
    // The result was plausible and wrong, which is the failure this whole
    // mechanism exists to prevent.
    wire bufs_ready = (want_mask & nb_mask & ~kb_ready) == 3'd0;

    wire data_ready = (READY_CHECK == 0) ? 1'b1 : bufs_ready;

    generate
        if (DEMAND_BYTES > 0) begin : G_BW_LIMIT
            sram_port #(
                .DEMAND_BYTES(DEMAND_BYTES),
                .PORT_BYTES(PORT_BYTES)
            ) u_port (
                .clk(clk), .rst_n(rst_n),
                .enable(step_wants), .ready(port_ready), .stalled(port_stalled),
                .ratio(port_ratio),
                .step_count(sram_steps), .stall_count(sram_stalls)
            );
        end else begin : G_NO_LIMIT
            assign port_ready   = 1'b1;
            assign port_stalled = 1'b0;
            assign sram_steps   = 32'd0;
            assign sram_stalls  = 32'd0;
            assign port_ratio   = 4'd1;
        end
    endgenerate

    // Both limits in one signal: the array advances only when the clock can
    // supply the step AND the buffer it would read is complete. They are
    // separate failures (bandwidth vs latency) but the consequence is the
    // same, and `en = step_en` at the array is what makes them safe.
    wire can_step = port_ready && data_ready;
    wire starve   = step_wants && !data_ready;

    reg [31:0] starve_cnt;
    always @(posedge clk) begin
        if (!rst_n)      starve_cnt <= 32'd0;
        else if (starve) starve_cnt <= starve_cnt + 32'd1;
    end
    assign starve_cycles = starve_cnt;

    // ---- run counter ------------------------------------------------------
    // `running` must be a register: combinational active = en && ... closes a
    // loop with en = active and simulates as X (found in stage 2b).
    // The counter advances only when the memory can supply the step, so a
    // bandwidth shortfall shows up as real elapsed cycles.
    reg running;

    assign run_kb  = kb_idx;
    assign run_buf = buf_idx;

    always @(posedge clk) begin
        if (!rst_n) begin
            t_cycle  <= 16'd0;
            running  <= 1'b0;
            kb_idx   <= 8'd0;
            buf_idx  <= 2'd0;
            addr_idx <= {KW{1'b0}};
        end else if (start) begin
            t_cycle  <= 16'd0;
            running  <= 1'b1;
            kb_idx   <= 8'd0;
            buf_idx  <= 2'd0;
            addr_idx <= {KW{1'b0}};
        end else if (running && can_step) begin
            if (t_cycle + 16'd1 >= TOTAL)
                running <= 1'b0;
            t_cycle <= t_cycle + 16'd1;
            if (addr_idx == ADDR_LAST) begin
                addr_idx <= {KW{1'b0}};
                kb_idx   <= kb_idx + 8'd1;
                buf_idx  <= (buf_idx == NB - 2'd1) ? 2'd0 : buf_idx + 2'd1;
            end else begin
                addr_idx <= addr_idx + 1'b1;
            end
        end
    end

    assign sram_ratio = port_ratio;
    assign active  = running;
    assign step_en = running && can_step;

    // ---- skewed reads -----------------------------------------------------
    // Buffer selection is a two-entry lookup: only the current k-block and the
    // one before it can be read, because the skew j < S and the buffers are
    // K_BLOCK deep (an assumption the parameters must respect; see the note at
    // the end of the module). This also removes the division Icarus rejected
    // inside generate bodies, which turned out to be the right answer anyway.
    genvar j, gb;

    generate
        if (R_SPLIT == 1) begin : G_GEMM
            // ---- classic skewed reduction (unchanged) --------------------
            for (j = 0; j < S; j = j + 1) begin : G_READ
                wire         neg;
                wire         same_kb;
                wire [1:0]   bidx;
                wire [KW-1:0] addr;
                wire [DATA_W-1:0] a_val;
                wire [DATA_W-1:0] b_val;

                // Out of range in either direction: before the first index, or
                // past the last one (gi >= N_KB*K_BLOCK). Both must emit zero,
                // not read an unloaded buffer.
                assign neg     = (gk < j) || ((gk - j) >= N_KB * K_BLOCK);
                // gi = gk - j sits in the previous k-block exactly when the
                // skew j crosses the current in-block address.
                assign same_kb = (addr_idx >= j);
                assign bidx    = same_kb ? buf_idx : buf_prv;
                assign addr    = addr_idx - j;

                // Word-addressed storage: fetch the word, then select the
                // byte. The select is one small mux per bank on the read path,
                // which is cheap next to a write port per stored bit.
                wire [WW-1:0]     waddr = addr >> SHIFT;
                wire [1:0]        bpos  = addr & (LD_WAYS - 1);
                wire [WORD_W-1:0] aw = (bidx == 2'd0) ? a_m0[j * WDEPTH + waddr] :
                                       (bidx == 2'd1) ? a_m1[j * WDEPTH + waddr] :
                                                        a_m2[j * WDEPTH + waddr];
                wire [WORD_W-1:0] bw = (bidx == 2'd0) ? b_m0[j * WDEPTH + waddr] :
                                       (bidx == 2'd1) ? b_m1[j * WDEPTH + waddr] :
                                                        b_m2[j * WDEPTH + waddr];
                assign a_val = aw[DATA_W*bpos +: DATA_W];
                assign b_val = bw[DATA_W*bpos +: DATA_W];

                assign a_out_packed[DATA_W*j +: DATA_W] =
                    neg ? {DATA_W{1'b0}} : a_val;
                assign b_out_packed[DATA_W*j +: DATA_W] =
                    neg ? {DATA_W{1'b0}} : b_val;
            end
        end else begin : G_GEMV
            // ---- K split across segments ---------------------------------
            // Within each k-block, segment j reads its own contiguous chunk:
            // addr_idx runs 0..SEG-1 and segment j reads addr_idx + j*SEG.
            // No wrap and no skew -- every byte a segment needs is in the
            // SAME k-block, because the split is inside the block.
            //
            // A: ONE activation vector shared by every segment. In a GEMV
            //    there is a single A[k] per k, not one per row, so the value
            //    comes from row 0 of the A buffer regardless of which segment
            //    is asking. Reading a_m[j*...] would give each segment a
            //    different activation and the summed result would be
            //    meaningless -- caught by the reference test, which passed at
            //    all-ones (every row identical) and failed on real values.
            //
            // B: S bytes per segment, one per array column, strided in memory
            //    as b_m[col*K_BLOCK + k].
            for (j = 0; j < S; j = j + 1) begin : G_READ
                wire              in_range;
                wire [KW-1:0]     addr;
                wire [DATA_W-1:0] a_val;

                assign addr     = addr_idx + j * SEG;
                assign in_range = (j < R_SPLIT) && (gk < N_KB * SEG);

                wire [WW-1:0]     waddr = addr >> SHIFT;
                wire [1:0]        bpos  = addr & (LD_WAYS - 1);
                wire [WORD_W-1:0] aw = (buf_idx == 2'd0) ? a_m0[waddr] :
                                       (buf_idx == 2'd1) ? a_m1[waddr] :
                                                           a_m2[waddr];
                assign a_val = aw[DATA_W*bpos +: DATA_W];

                assign a_out_packed[DATA_W*j +: DATA_W] =
                    in_range ? a_val : {DATA_W{1'b0}};
            end

            // B lanes: R_SPLIT segments x S columns, flattened as
            // b_out_packed[8*(seg*S + col)].
            if (R_SPLIT > 0) begin : G_B
                for (j = 0; j < R_SPLIT; j = j + 1) begin : G_SEG
                    for (gb = 0; gb < S; gb = gb + 1) begin : G_COL
                        wire              in_range;
                        wire [KW-1:0]     addr;
                        wire [DATA_W-1:0] b_val;

                        assign addr     = addr_idx + j * SEG;
                        assign in_range = (gk < N_KB * SEG);

                        wire [WW-1:0]     waddr = addr >> SHIFT;
                        wire [1:0]        bpos  = addr & (LD_WAYS - 1);
                        wire [WORD_W-1:0] bw =
                            (buf_idx == 2'd0) ? b_m0[gb * WDEPTH + waddr] :
                            (buf_idx == 2'd1) ? b_m1[gb * WDEPTH + waddr] :
                                                b_m2[gb * WDEPTH + waddr];
                        assign b_val = bw[DATA_W*bpos +: DATA_W];

                        assign b_out_packed[DATA_W*(j*S + gb) +: DATA_W] =
                            in_range ? b_val : {DATA_W{1'b0}};
                    end
                end
            end
        end
    endgenerate

endmodule

`default_nettype wire
