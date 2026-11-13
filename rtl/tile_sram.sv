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
    parameter int R_SPLIT      = 1
) (
    input  wire                  clk,
    input  wire                  rst_n,

    // ---- wide load port: 2*S bytes per cycle, one reduction index --------
    input  wire                  ld_en,
    input  wire [AW-1:0]         ld_k,        // index within the k-block
    input  wire signed [8*S-1:0] ld_a_data,   // A[0..S-1][k], one byte per bank
    input  wire signed [8*S-1:0] ld_b_data,   // B[k][0..S-1], one byte per bank
    input  wire [1:0]            ld_buf_sel,  // buffer to write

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
    // A: one byte per array row (R_SPLIT of them carry data in GEMV mode).
    // B: R_SPLIT segments of S columns each. With R_SPLIT=1 this is 8*S, so
    //    the port width is unchanged for every existing user.
    output wire signed [8*S-1:0]              a_out_packed,
    output wire signed [8*S*R_SPLIT-1:0]      b_out_packed,

    // ---- bandwidth counters (for measurement, not for control) -----------
    output wire [31:0]           sram_steps,
    output wire [31:0]           sram_stalls,
    output wire [3:0]            sram_ratio
);

    localparam int DEPTH = S * K_BLOCK;
    localparam int KW    = (K_BLOCK <= 2) ? 1 : $clog2(K_BLOCK);
    // Steps the reduction runs for. GEMM walks the whole K because the rows are
    // skewed by j and each row sees a delayed copy of the same stream. GEMV
    // splits k across R segments, so each segment only walks K/R steps -- the
    // run is R times shorter, which is the entire point of the split.
    localparam int TOTAL = (N_KB * K_BLOCK) / R_SPLIT + 2 * S - 1;
    // Width of one segment's k range, rounded up. K_BLOCK is a multiple of
    // R_SPLIT in every configuration we build, so this is exact.
    localparam int SEG = (K_BLOCK + R_SPLIT - 1) / R_SPLIT;

    // Three flat arrays per operand: Icarus crashes on 2-D unpacked arrays, and
    // flat arrays also map directly onto separate physical macros.
    reg signed [7:0] a_m0 [0:DEPTH-1];
    reg signed [7:0] a_m1 [0:DEPTH-1];
    reg signed [7:0] a_m2 [0:DEPTH-1];
    reg signed [7:0] b_m0 [0:DEPTH-1];
    reg signed [7:0] b_m1 [0:DEPTH-1];
    reg signed [7:0] b_m2 [0:DEPTH-1];

    // ---- wide load into the selected buffer -------------------------------
    genvar i;
    generate
        for (i = 0; i < S; i = i + 1) begin : G_LOAD
            always @(posedge clk) begin
                if (ld_en) begin
                    case (ld_buf_sel)
                        2'd0: begin
                            a_m0[i * K_BLOCK + ld_k[KW-1:0]] <= ld_a_data[8*i +: 8];
                            b_m0[i * K_BLOCK + ld_k[KW-1:0]] <= ld_b_data[8*i +: 8];
                        end
                        2'd1: begin
                            a_m1[i * K_BLOCK + ld_k[KW-1:0]] <= ld_a_data[8*i +: 8];
                            b_m1[i * K_BLOCK + ld_k[KW-1:0]] <= ld_b_data[8*i +: 8];
                        end
                        default: begin
                            a_m2[i * K_BLOCK + ld_k[KW-1:0]] <= ld_a_data[8*i +: 8];
                            b_m2[i * K_BLOCK + ld_k[KW-1:0]] <= ld_b_data[8*i +: 8];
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

    // ---- run counter ------------------------------------------------------
    // `running` must be a register: combinational active = en && ... closes a
    // loop with en = active and simulates as X (found in stage 2b).
    // The counter advances only when the memory can supply the step, so a
    // bandwidth shortfall shows up as real elapsed cycles.
    reg running;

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

    localparam [1:0]       NB      = N_BUF;
    localparam [KW-1:0]    KB_LAST = K_BLOCK - 1;
    // GEMV counts within a segment, not the whole block: row j reads
    // addr_idx + j*SEG, so addr_idx only needs to reach SEG-1. Getting this
    // wrong (leaving the counter at K_BLOCK) makes row j read past its own
    // chunk and into the next k-block's data -- found in simulation as row 1
    // returning k=96 where k=32 was expected.
    localparam [KW-1:0]    ADDR_LAST = (R_SPLIT == 1) ? KB_LAST : (SEG - 1);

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
        end else if (running && port_ready) begin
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
    assign step_en = running && port_ready;

    wire [15:0] gk = t_cycle;              // global reduction index

    // ---- skewed reads -----------------------------------------------------
    // Buffer selection is a two-entry lookup: only the current k-block and the
    // one before it can be read, because the skew j < S and the buffers are
    // K_BLOCK deep (an assumption the parameters must respect; see the note at
    // the end of the module). This also removes the division Icarus rejected
    // inside generate bodies, which turned out to be the right answer anyway.
    genvar j, gb;
    wire [1:0] buf_prv = (buf_idx == 2'd0) ? NB - 2'd1 : buf_idx - 2'd1;

    generate
        if (R_SPLIT == 1) begin : G_GEMM
            // ---- classic skewed reduction (unchanged) --------------------
            for (j = 0; j < S; j = j + 1) begin : G_READ
                wire         neg;
                wire         same_kb;
                wire [1:0]   bidx;
                wire [KW-1:0] addr;
                wire signed [7:0] a_val;
                wire signed [7:0] b_val;

                // Out of range in either direction: before the first index, or
                // past the last one (gi >= N_KB*K_BLOCK). Both must emit zero,
                // not read an unloaded buffer.
                assign neg     = (gk < j) || ((gk - j) >= N_KB * K_BLOCK);
                // gi = gk - j sits in the previous k-block exactly when the
                // skew j crosses the current in-block address.
                assign same_kb = (addr_idx >= j);
                assign bidx    = same_kb ? buf_idx : buf_prv;
                assign addr    = addr_idx - j;

                assign a_val = (bidx == 2'd0) ? a_m0[j * K_BLOCK + addr] :
                               (bidx == 2'd1) ? a_m1[j * K_BLOCK + addr] :
                                                a_m2[j * K_BLOCK + addr];
                assign b_val = (bidx == 2'd0) ? b_m0[j * K_BLOCK + addr] :
                               (bidx == 2'd1) ? b_m1[j * K_BLOCK + addr] :
                                                b_m2[j * K_BLOCK + addr];

                assign a_out_packed[8*j +: 8] = neg ? 8'sd0 : a_val;
                assign b_out_packed[8*j +: 8] = neg ? 8'sd0 : b_val;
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
                wire signed [7:0] a_val;

                assign addr     = addr_idx + j * SEG;
                assign in_range = (j < R_SPLIT) && (gk < N_KB * SEG);

                assign a_val = (buf_idx == 2'd0) ? a_m0[addr] :
                               (buf_idx == 2'd1) ? a_m1[addr] :
                                                   a_m2[addr];

                assign a_out_packed[8*j +: 8] = in_range ? a_val : 8'sd0;
            end

            // B lanes: R_SPLIT segments x S columns, flattened as
            // b_out_packed[8*(seg*S + col)].
            if (R_SPLIT > 0) begin : G_B
                for (j = 0; j < R_SPLIT; j = j + 1) begin : G_SEG
                    for (gb = 0; gb < S; gb = gb + 1) begin : G_COL
                        wire              in_range;
                        wire [KW-1:0]     addr;
                        wire signed [7:0] b_val;

                        assign addr     = addr_idx + j * SEG;
                        assign in_range = (gk < N_KB * SEG);

                        assign b_val = (buf_idx == 2'd0) ? b_m0[gb * K_BLOCK + addr] :
                                       (buf_idx == 2'd1) ? b_m1[gb * K_BLOCK + addr] :
                                                           b_m2[gb * K_BLOCK + addr];

                        assign b_out_packed[8*(j*S + gb) +: 8] =
                            in_range ? b_val : 8'sd0;
                    end
                end
            end
        end
    endgenerate

endmodule

`default_nettype wire
