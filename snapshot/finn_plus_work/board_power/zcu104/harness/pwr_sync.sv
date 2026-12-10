// Copyright (C) 2026, Changhong Li
//
// Three-flop synchroniser for a quasi-static level from another clock domain (here: PS GPIO).
// The path into the first flop is declared false in harness.xdc (it starts at the PS EMIO GPIO outputs).
`timescale 1ns / 1ps

module pwr_sync #(
	parameter bit  INIT = 1'b0
)(
	input  logic  clk,
	input  logic  d,
	output logic  q
);
	(* ASYNC_REG = "TRUE" *)
	logic [2:0]  Sync = {3{INIT}};
	always_ff @(posedge clk)  Sync <= { Sync[1:0], d };
	assign	q = Sync[2];
endmodule : pwr_sync
