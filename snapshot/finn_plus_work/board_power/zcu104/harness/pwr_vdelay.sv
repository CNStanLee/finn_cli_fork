// Copyright (C) 2026, Changhong Li
//
// Valid delay for a free-running pipeline without handshake: q is d delayed by N clock edges.
// With sim.py's convention ("input t is sampled by edge t; the output of input k is visible after edge
// k + latency - 1") the output of a beat presented in cycle c is on the DUT output in cycle c + latency,
// i.e. N = latency_cycles of info.json.
// No reset: the harness holds its reset (in_valid low) for longer than N cycles.
`timescale 1ns / 1ps

module pwr_vdelay #(
	parameter int unsigned  N = 10
)(
	input  logic  clk,
	input  logic  d,
	output logic  q
);
	if(N == 0) begin : genNone
		assign	q = d;
	end : genNone
	else begin : genDelay
		(* shreg_extract = "no" *)
		logic [N-1:0]  Dly = '0;
		always_ff @(posedge clk) begin
			Dly[0] <= d;
			for(int unsigned  i = 1; i < N; i++)  Dly[i] <= Dly[i-1];
		end
		assign	q = Dly[N-1];
	end : genDelay
endmodule : pwr_vdelay
