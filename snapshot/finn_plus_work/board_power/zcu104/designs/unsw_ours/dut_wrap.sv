// Copyright (C) 2026, Changhong Li
//
// DUT wrapper of the board-power harness for "UNSW Ours": module top(clk, din[592:0], dout[10:0]),
// a free-running pipeline without handshake or reset, one input per cycle, latency 9 cycles (35 of the 593 input bits are used by the network).
// DONT_TOUCH keeps the design's boundary: nothing of the harness (constant ROM bits, the checker) is optimised
// into the design or the other way round, and the utilisation report has the design as one hierarchy.
`timescale 1ns / 1ps

module dut_wrap #(
	parameter int unsigned  IN_W    = 593,
	parameter int unsigned  OUT_W   = 11,
	parameter int unsigned  LATENCY = 9
)(
	input  logic  clk,
	input  logic  rst,       // unused: the design has no reset
	input  logic [IN_W-1:0]   in_data,
	input  logic              in_valid,
	output logic              in_ready,
	output logic [OUT_W-1:0]  out_data,
	output logic              out_valid,
	output logic              exp_restart,
	output logic [7:0]        status
);
	assign	in_ready = 1'b1;
	assign	status   = 8'h00;
	assign	exp_restart = 1'b0;

	(* DONT_TOUCH = "yes" *)
	top dut (.clk(clk), .din(in_data), .dout(out_data));

	pwr_vdelay #(.N(LATENCY)) vdelay (.clk(clk), .d(in_valid), .q(out_valid));

endmodule : dut_wrap
