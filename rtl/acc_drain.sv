`timescale 1ns/1ps
// Copyright 2026 infchip
// SPDX-License-Identifier: Apache-2.0
//
// acc_drain -- stream S*S accumulators out one row per cycle.
//
// Why this block exists: sys_array exposes acc_packed combinationally, which at
// S=128 is S*S*32 = 64 KB of wires. That is not routable, and it means results
// cannot leave the chip. A drain port turns it into a sane sequential interface.
//
// Granularity choice (one row per cycle, not one value):
//
//   one value/cycle : S*S = 16,384 cycles  -> 305% of a K=5120 reduction
//   one row/cycle   : S      = 128 cycles  -> 2.4%
//
// So a row is the smallest granularity that is not absurd. The port is
// S*32 bits per cycle (512 B at S=128), which is the same width class as the
// operand feed and therefore already plausible to route.
//
// Ping-pong accumulators would hide even the 2.4%, but cost a second S*S*32
// register array. At S=128 that doubles a 64 KB structure to save 2.4% of
// time -- not worth it. It *would* be worth it for small tiles or short K, so
// the decision is recorded here rather than assumed.
//
// Protocol: pulse `drain` for one cycle (typically when the reduction finishes).
// Rows emerge one per cycle, `drain_valid` high, `drain_row` counting 0..S-1.
// `drain_done` pulses after the last row.

`default_nettype none

module acc_drain #(
    parameter int S     = 8,
    parameter int W_ACC = 32
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // live accumulator bus from the array (read only during drain)
    input  wire signed [W_ACC*S*S-1:0]   acc_packed,

    input  wire                          drain,        // start draining
    output wire                          drain_busy,
    output reg  [7:0]                    drain_row,
    output wire signed [W_ACC*S-1:0]     drain_data,    // one row per cycle
    output wire                          drain_valid,
    output reg                           drain_done
);

    localparam int RW = (S <= 2) ? 1 : $clog2(S);

    reg [7:0] row_r;
    reg       active_r;

    // ---- drain sequencer --------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            row_r      <= 8'd0;
            active_r   <= 1'b0;
            drain_row  <= 8'd0;
            drain_done <= 1'b0;
        end else begin
            drain_done <= 1'b0;
            if (drain) begin
                active_r  <= 1'b1;
                row_r     <= 8'd0;
                drain_row <= 8'd0;
            end else if (active_r) begin
                if (row_r == S - 1) begin
                    active_r   <= 1'b0;
                    drain_done <= 1'b1;
                end else begin
                    row_r     <= row_r + 8'd1;
                    drain_row <= row_r + 8'd1;
                end
            end
        end
    end

    assign drain_busy  = active_r;
    assign drain_valid = active_r;
    assign drain_data  = acc_packed[W_ACC*S*row_r[RW-1:0] +: W_ACC*S];

endmodule

`default_nettype wire
