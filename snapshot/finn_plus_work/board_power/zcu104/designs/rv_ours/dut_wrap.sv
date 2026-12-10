// Copyright (C) 2026, Changhong Li
//
// DUT wrapper of the board-power harness for "rv_ours": the PicoRV32 SoC of the offload experiment,
//   rv_soc(clk, resetn, io_in[31:0], io_out[31:0], io_valid, trap), MEM_WORDS = 3072,
// kernel: da4ml graph of the sparse JSC model via Clava (da_fn).
// Its block RAM holds the board image designs/rv_ours/fw/kernel.hex (designs/rv_common/board.c): the deployed program
// with the 16 inputs of every inference taken from 8 real test vectors in the program memory instead of the input
// port; it runs forever and writes the 5 results of every inference to io_out.
//   - The processor is out of reset only while the stimulus is enabled (ACT phase); in the CLK phase it is held in
//     reset with the clock running. Every ACT phase therefore starts the program, and its output sequence, again:
//     exp_restart tells the checker to go back to the first expected word.
//   - out_valid / out_data are io_valid / io_out: every word the program writes is checked.
//   - status[0] is a sticky trap flag (the program never traps).
// DONT_TOUCH keeps the SoC's boundary (no optimisation across it, one hierarchy in the reports).
`timescale 1ns / 1ps

module dut_wrap #(
	parameter int unsigned  IN_W    = 32,
	parameter int unsigned  OUT_W   = 32,
	parameter int unsigned  LATENCY = 0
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
	logic  resetn = 0;
	always_ff @(posedge clk)  resetn <= !rst && in_valid;

	uwire  trap;
	(* DONT_TOUCH = "yes" *)
	rv_soc #(
		.MEM_WORDS(3072),
		.INIT("/mnt/data6/finn_plus_work/board_power/zcu104/designs/rv_ours/fw/kernel.hex")
	) dut (
		.clk(clk), .resetn(resetn),
		.io_in(in_data[31:0]),
		.io_out(out_data), .io_valid(out_valid),
		.trap(trap)
	);

	logic  Trapped = 0;
	always_ff @(posedge clk) begin
		if(rst)  Trapped <= 0;
		else if(trap && resetn)  Trapped <= 1;
	end

	assign	in_ready    = 1'b1;
	assign	exp_restart = !resetn;
	assign	status      = { 7'h00, Trapped };

endmodule : dut_wrap
