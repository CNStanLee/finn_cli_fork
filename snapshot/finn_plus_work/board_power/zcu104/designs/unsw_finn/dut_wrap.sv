// Copyright (C) 2026, Changhong Li
//
// DUT wrapper of the board-power harness for "UNSW FINN": the archived original-FINN stitched IP of the UNSW-NB15
// MLP (unsw_fc_w2_a2_1000_unfold_test20_na, unpruned W2A2, fully unrolled; finn_design_wrapper): AXI-stream,
// 1200-bit input beat (600 x int2), 8-bit output beat (bit 0: the bipolar result), one frame per beat.
// The streams connect directly to the harness: stimulus valid/ready in, output valid to the checker, which is
// always ready. DONT_TOUCH keeps the design's boundary (no optimisation across it, one hierarchy in the reports).
`timescale 1ns / 1ps

module dut_wrap #(
	parameter int unsigned  IN_W    = 1200,
	parameter int unsigned  OUT_W   = 8,
	parameter int unsigned  LATENCY = 30
)(
	input  logic  clk,
	input  logic  rst,
	input  logic [IN_W-1:0]   in_data,
	input  logic              in_valid,
	output logic              in_ready,
	output logic [OUT_W-1:0]  out_data,
	output logic              out_valid,
	output logic              exp_restart,
	output logic [7:0]        status
);
	assign	status      = 8'h00;
	assign	exp_restart = 1'b0;

	logic  rst_n = 0;
	always_ff @(posedge clk)  rst_n <= !rst;

	(* DONT_TOUCH = "yes" *)
	finn_design_wrapper dut (
		.ap_clk(clk), .ap_rst_n(rst_n),
		.s_axis_0_tdata(in_data), .s_axis_0_tvalid(in_valid), .s_axis_0_tready(in_ready),
		.m_axis_0_tdata(out_data), .m_axis_0_tvalid(out_valid), .m_axis_0_tready(1'b1)
	);

endmodule : dut_wrap
