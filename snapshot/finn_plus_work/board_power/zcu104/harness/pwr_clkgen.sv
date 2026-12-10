// Copyright (C) 2026, Changhong Li
//
// DUT clock: MMCM fed by the PS pl_clk0, output through a gating global buffer so that the PS can stop the whole
// DUT clock tree.
//   f_dut = f_in * MULT / (DIVCLK * DIV0)
//
// The enable is a PS GPIO level, asynchronous to the MMCM output. The buffer is a BUFGCTRL (the BUFGCE primitive
// with its select pins exposed) used as a glitch-free clock switch between the MMCM clock (I0) and constant 0 (I1,
// ignored as a clock): the SELECT pins, unlike the CE pin of a plain BUFGCE, pass through a master/slave latch pair
// clocked by I0 and may change at any time; the output stops after a falling edge and restarts with a whole pulse.
// (CE_TYPE = "HARDSYNC" of the BUFGCE would do the same with a three-flop synchroniser, but Vivado 2022.2 accepts
// it for Versal only.) The clock is also held off while the MMCM is not locked. The MMCM reset is a PS GPIO level
// as well (asynchronous input).
`timescale 1ns / 1ps

module pwr_clkgen #(
	parameter real          CLKIN_PERIOD_NS = 10.0,
	parameter int unsigned  MULT   = 15,
	parameter int unsigned  DIVCLK = 1,
	parameter int unsigned  DIV0   = 3
)(
	input  logic  clk_in,
	input  logic  a_mmcm_rst,
	input  logic  a_clk_en,
	output logic  clk_dut,
	output logic  locked
);
	uwire  clk_fb;
	uwire  clk_mmcm;
	MMCME4_BASE #(
		.BANDWIDTH("OPTIMIZED"),
		.CLKIN1_PERIOD(CLKIN_PERIOD_NS),
		.DIVCLK_DIVIDE(DIVCLK),
		.CLKFBOUT_MULT_F(1.0 * MULT),
		.CLKFBOUT_PHASE(0.0),
		.CLKOUT0_DIVIDE_F(1.0 * DIV0),
		.CLKOUT0_DUTY_CYCLE(0.5),
		.CLKOUT0_PHASE(0.0),
		.STARTUP_WAIT("FALSE")
	) u_mmcm (
		.CLKIN1(clk_in),
		.CLKFBIN(clk_fb),
		.CLKFBOUT(clk_fb),
		.CLKFBOUTB(),
		.CLKOUT0(clk_mmcm),
		.CLKOUT0B(),
		.CLKOUT1(), .CLKOUT1B(),
		.CLKOUT2(), .CLKOUT2B(),
		.CLKOUT3(), .CLKOUT3B(),
		.CLKOUT4(), .CLKOUT5(), .CLKOUT6(),
		.LOCKED(locked),
		.PWRDWN(1'b0),
		.RST(a_mmcm_rst)
	);

	uwire  en = a_clk_en && locked;
	BUFGCTRL #(
		.INIT_OUT(0),
		.PRESELECT_I0("FALSE"),
		.PRESELECT_I1("TRUE"),      // starts gated off
		.IS_S1_INVERTED(1'b1)       // S1 = !en: I1 (constant 0) selected while the clock is disabled
	) u_bufg (
		.I0(clk_mmcm), .S0(en), .CE0(1'b1), .IGNORE0(1'b0),
		.I1(1'b0),     .S1(en), .CE1(1'b1), .IGNORE1(1'b1),
		.O(clk_dut)
	);

endmodule : pwr_clkgen
