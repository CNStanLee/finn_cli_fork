// Copyright (C) 2026, Changhong Li
// The deployed soft core, for place and route on the ZCU104 (xczu7ev): PicoRV32 (rv_core.vh) with a block-RAM
// program memory sized to the kernel image (code, constants, data, stack) and initialised from it, and a 32-bit
// memory-mapped input and output port (address bit 28) through which inputs arrive and results leave.
module rv_soc #(
	parameter integer MEM_WORDS = 2048,
	parameter INIT = "/mnt/data6/finn_plus_work/cpu_offload/riscv/deploy/Ddense/kernel.hex"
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

	// Copyright (C) 2026, Changhong Li
// The PicoRV32 configuration used for the offload experiment (shared by tb.v and rv_soc.v): RV32IM with the
// single-cycle barrel shifter, the fast (DSP) multiplier and the divider, 32-bit cycle/instret counters, no IRQ, no
// compressed ISA.
	picorv32 #(
		.ENABLE_COUNTERS(1),
		.ENABLE_COUNTERS64(0),
		.ENABLE_REGS_DUALPORT(1),
		.BARREL_SHIFTER(1),
		.COMPRESSED_ISA(0),
		.ENABLE_MUL(0),
		.ENABLE_FAST_MUL(1),
		.ENABLE_DIV(1),
		.ENABLE_IRQ(0),
		.CATCH_MISALIGN(1),
		.CATCH_ILLINSN(1)
	) cpu (
		.clk(clk), .resetn(resetn), .trap(trap),
		.mem_valid(mem_valid), .mem_instr(mem_instr), .mem_ready(mem_ready),
		.mem_addr(mem_addr), .mem_wdata(mem_wdata), .mem_wstrb(mem_wstrb), .mem_rdata(mem_rdata)
	);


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
