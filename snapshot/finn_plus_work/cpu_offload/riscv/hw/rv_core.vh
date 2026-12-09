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
