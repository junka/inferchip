`timescale 1ns/1ps
// Standalone timing probe for sys_array. Not part of the build; used to reason
// about the exact cycle at which each PE finishes.
//
// Drives A = all ones, B = all ones, K = S, and prints the accumulator of
// PE(S-1,S-1) each cycle so the wavefront can be observed directly.

`default_nettype none

module tb_probe;
    localparam int S = 4;
    localparam int K = 4;
    localparam int W = 32;

    reg clk = 0, rst_n = 0, clear = 0, en = 0;
    reg signed [8*S-1:0] a_in = 0, b_in = 0;
    wire signed [W*S*S-1:0] acc;

    always #5 clk = ~clk;

    sys_array #(.S(S), .W_ACC(W)) dut (
        .clk(clk), .rst_n(rst_n), .clear(clear), .en(en),
        .a_in_packed(a_in), .b_in_packed(b_in), .acc_packed(acc)
    );

    integer t, r, c;
    integer issue, drain, total;
    reg signed [7:0] av [0:7];
    reg signed [7:0] bv [0:7];
    integer idx;

    initial begin
        issue = K + S - 1;
        drain = S;
        total = issue + drain;

        repeat (3) @(posedge clk);
        rst_n = 1;
        @(posedge clk);

        for (t = 0; t < total; t = t + 1) begin
            // build skewed inputs
            for (r = 0; r < S; r = r + 1)
                av[r] = (t - r >= 0 && t - r < K) ? 8'sd1 : 8'sd0;
            for (c = 0; c < S; c = c + 1)
                bv[c] = (t - c >= 0 && t - c < K) ? 8'sd1 : 8'sd0;

            a_in = 0;
            b_in = 0;
            for (r = 0; r < S; r = r + 1) a_in[8*r +: 8] = av[r];
            for (c = 0; c < S; c = c + 1) b_in[8*c +: 8] = bv[c];
            clear = (t == 0) ? 1'b1 : 1'b0;
            en = 1'b1;

            @(posedge clk);
            $display("t=%0d  acc(0,0)=%0d acc(%0d,%0d)=%0d acc(%0d,%0d)=%0d",
                     t, $signed(acc[W*(0*S+0) +: W]),
                     S-1, S-1, $signed(acc[W*((S-1)*S+(S-1)) +: W]),
                     S-1, 0, $signed(acc[W*((S-1)*S+0) +: W]));
        end
        $display("total=%0d issue=%0d drain=%0d ; expect all PEs = %0d", total, issue, drain, K);
        $finish;
    end
endmodule

`default_nettype wire
