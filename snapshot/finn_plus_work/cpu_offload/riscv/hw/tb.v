// Copyright (C) 2026, Changhong Li
// Simulation of the RISC-V offload benchmark: PicoRV32 (RV32IM, configured as in rv_soc.v) with a 4 MB memory that
// answers one cycle after a request, as a block RAM does (PicoRV32's own testbench_ez / PicoSoC scheme).
// Memory-mapped IO: a store to 0x10000000 prints the value, a store to 0x10000004 ends the simulation.
// usage (Verilator): +hex=<firmware word hex>
`timescale 1 ns / 1 ps
module tb;
	reg clk = 1;
	reg resetn = 0;
	always #1 clk = ~clk;

	wire trap, mem_valid, mem_instr;
	reg mem_ready = 0;
	wire [31:0] mem_addr, mem_wdata;
	wire [3:0] mem_wstrb;
	reg [31:0] mem_rdata = 0;
	reg [31:0] memory [0:(1 << 20) - 1];
	reg [64*8-1:0] hex;
	reg [63:0] cycles = 0;
	integer i;

	initial begin
		for (i = 0; i < (1 << 20); i = i + 1) memory[i] = 0;
		if (!$value$plusargs("hex=%s", hex)) begin
			$display("no +hex"); $finish;
		end
		$readmemh(hex, memory);
		repeat (10) @(posedge clk);
		resetn <= 1;
	end

	`include "rv_core.vh"

	always @(posedge clk) begin
		cycles <= cycles + 1;
		if (trap) begin
			$display("TRAP at cycle %0d", cycles);
			$finish;
		end
		mem_ready <= 0;
		if (mem_valid && !mem_ready) begin
			mem_ready <= 1;
			if (mem_addr[31:28] == 4'h1) begin
				if (|mem_wstrb) begin
					if (mem_addr[3:0] == 4'h0) $display("IO %0d", mem_wdata);
					else begin
						$display("DONE %0d", cycles);
						$finish;
					end
				end
			end else begin
				mem_rdata <= memory[mem_addr[21:2]];
				if (mem_wstrb[0]) memory[mem_addr[21:2]][ 7: 0] <= mem_wdata[ 7: 0];
				if (mem_wstrb[1]) memory[mem_addr[21:2]][15: 8] <= mem_wdata[15: 8];
				if (mem_wstrb[2]) memory[mem_addr[21:2]][23:16] <= mem_wdata[23:16];
				if (mem_wstrb[3]) memory[mem_addr[21:2]][31:24] <= mem_wdata[31:24];
			end
		end
	end
endmodule
