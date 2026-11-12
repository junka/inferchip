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
    parameter int PORT_BYTES   = 64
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
    output wire signed [8*S-1:0] a_out_packed,
    output wire signed [8*S-1:0] b_out_packed,

    // ---- bandwidth counters (for measurement, not for control) -----------
    output wire [31:0]           sram_steps,
    output wire [31:0]           sram_stalls,
    output wire [3:0]            sram_ratio
);

    localparam int DEPTH = S * K_BLOCK;
    localparam int KW    = (K_BLOCK <= 2) ? 1 : $clog2(K_BLOCK);
    localparam int TOTAL = N_KB * K_BLOCK + 2 * S - 1;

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

    always @(posedge clk) begin
        if (!rst_n) begin
            t_cycle <= 16'd0;
            running <= 1'b0;
        end else if (start) begin
            t_cycle <= 16'd0;
            running <= 1'b1;
        end else if (running && port_ready) begin
            if (t_cycle + 16'd1 >= TOTAL)
                running <= 1'b0;
            t_cycle <= t_cycle + 16'd1;
        end
    end

    assign sram_ratio = port_ratio;
    assign active  = running;
    assign step_en = running && port_ready;

    wire [15:0] gk = t_cycle;              // global reduction index
    wire [7:0]  kb_now;
    assign run_kb  = gk / K_BLOCK;
    assign run_buf = (gk / K_BLOCK) % N_BUF;

    // ---- skewed reads -----------------------------------------------------
    // Buffer selection uses a small 3-entry lookup rather than division inside
    // the generate body (Icarus 12 rejects division/modulo there). Only three
    // k-block offsets matter for bank i: the current one and the two before it.
    genvar j;
    wire [7:0] kb_cur = gk / K_BLOCK;
    wire [1:0] buf_cur = kb_cur % N_BUF;
    wire [1:0] buf_prv = (buf_cur == 2'd0) ? 2'd2 : buf_cur - 2'd1;

    generate
        for (j = 0; j < S; j = j + 1) begin : G_READ
            wire [15:0]  gi;
            wire         neg;
            wire         same_kb;
            wire [1:0]   bidx;
            wire [KW-1:0] addr;
            wire signed [7:0] a_val;
            wire signed [7:0] b_val;

            // Out of range in either direction: before the first index, or past
            // the last one (gi >= N_KB*K_BLOCK). Both must emit zero, not read
            // an unloaded buffer.
            assign neg     = (gk < j) || ((gk - j) >= N_KB * K_BLOCK);
            assign gi      = (gk < j) ? 16'd0 : (gk - j);
            // gk and gi differ by j < S <= K_BLOCK, so gi is either in the same
            // k-block as gk (when the low bits of gk did not wrap) or the one
            // before. Compare k-block indices, not gi against j.
            assign same_kb = (gi[KW-1:0] <= gk[KW-1:0]);
            assign bidx    = same_kb ? buf_cur : buf_prv;
            assign addr    = gi[KW-1:0];

            assign a_val = (bidx == 2'd0) ? a_m0[j * K_BLOCK + addr] :
                           (bidx == 2'd1) ? a_m1[j * K_BLOCK + addr] :
                                            a_m2[j * K_BLOCK + addr];
            assign b_val = (bidx == 2'd0) ? b_m0[j * K_BLOCK + addr] :
                           (bidx == 2'd1) ? b_m1[j * K_BLOCK + addr] :
                                            b_m2[j * K_BLOCK + addr];

            assign a_out_packed[8*j +: 8] = neg ? 8'sd0 : a_val;
            assign b_out_packed[8*j +: 8] = neg ? 8'sd0 : b_val;
        end
    endgenerate

endmodule

`default_nettype wire
