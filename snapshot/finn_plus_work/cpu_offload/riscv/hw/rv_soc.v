// Copyright (C) 2026, Changhong Li
// The deployed soft core, for place and route on the ZCU104 (xczu7ev): PicoRV32 (rv_core.vh) with a block-RAM
// program memory sized to the kernel image (code, constants, data, stack) and initialised from it, and a 32-bit
// memory-mapped input and output port (address bit 28) through which inputs arrive and results leave.
module rv_soc #(
	parameter integer MEM_WORDS = 4096,
	parameter INIT = "kernel.hex"
) (
	input clk,
	input resetn,
	input [31:0] io_in,
	output reg [31:0] io_out,
	output reg io_valid,
	output trap
);
	wire mem_valid, mem_instr;
	reg mem_ready = 0;
	wire [31:0] mem_addr, mem_wdata;
	wire [3:0] mem_wstrb;
	wire [31:0] mem_rdata;
	reg [31:0] io_in_q, ram_q;
	reg io_sel = 0;
	(* ram_style = "block" *) reg [31:0] memory [0:MEM_WORDS - 1];
	initial $readmemh(INIT, memory);
	wire [$clog2(MEM_WORDS) - 1:0] wa = mem_addr[$clog2(MEM_WORDS) + 1:2];
	wire req = mem_valid && !mem_ready;
	integer b;

	`include "rv_core.vh"

	// block RAM, byte writes, one cycle read latency (Vivado's byte-write single-port template)
	always @(posedge clk) begin
		if (req && !mem_addr[28]) begin
			for (b = 0; b < 4; b = b + 1)
				if (mem_wstrb[b]) memory[wa][8 * b +: 8] <= mem_wdata[8 * b +: 8];
			ram_q <= memory[wa];
		end
	end

	always @(posedge clk) begin
		io_in_q <= io_in;
		mem_ready <= req;
		io_valid <= 0;
		if (req) begin
			io_sel <= mem_addr[28];
			if (mem_addr[28] && |mem_wstrb) begin
				io_out <= mem_wdata;
				io_valid <= 1;
			end
		end
	end

	assign mem_rdata = io_sel ? io_in_q : ram_q;
endmodule
