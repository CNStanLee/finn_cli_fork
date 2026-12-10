// Copyright (C) 2026, Changhong Li
//
// DUT wrapper of the board-power harness for the RadioML transformers rml_finn and rml_ours: the FINN stitched IP of
// pareto/rml/build_dense or build_1of4_ft4 as FINN implemented it out of context (structural netlist of
// finn_design_routed.dcp, finn_design_wrapper): AXI-stream, 32-bit input beat (FLOAT32), 8-bit output beat (INT8);
// one frame = 2048 input beats and 24 output beats.
// The input goes through a frame buffer and pacer (designs/rml_common/rml_framebuf.sv: whole frames only, one every
// 2304 cycles, the designs' own steady-state frame interval): both builds lose results when their MVAU outputs are
// back-pressured (FINN mvu_vvu_axi.sv "Overflowing output queue"; rml_ours once its input is back-pressured, rml_finn
// even without that), see designs/<design>/functional_check.txt. The null builds have the same frame buffer.
// The output connects directly to the checker, which is always ready. DONT_TOUCH keeps the design's boundary.
`timescale 1ns / 1ps

module dut_wrap #(
	parameter int unsigned  IN_W    = 32,
	parameter int unsigned  OUT_W   = 8,
	parameter int unsigned  LATENCY = 7090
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

	uwire [IN_W-1:0]  f_data;
	uwire  f_valid, f_ready;
	rml_framebuf #(.W(IN_W), .FRAME_IN(2048), .PACE(2304)) framebuf (
		.clk, .rst,
		.s_data(in_data), .s_valid(in_valid), .s_ready(in_ready),
		.m_data(f_data), .m_valid(f_valid), .m_ready(f_ready)
	);

	(* DONT_TOUCH = "yes" *)
	finn_design_wrapper dut (
		.ap_clk(clk), .ap_rst_n(rst_n),
		.s_axis_0_tdata(f_data), .s_axis_0_tvalid(f_valid), .s_axis_0_tready(f_ready),
		.m_axis_0_tdata(out_data), .m_axis_0_tvalid(out_valid), .m_axis_0_tready(1'b1),
		.sim_finish(1'b0)
	);

endmodule : dut_wrap
