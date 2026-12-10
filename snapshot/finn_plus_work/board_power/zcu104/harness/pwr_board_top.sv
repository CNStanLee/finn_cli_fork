// Copyright (C) 2026, Changhong Li
//
// ZCU104 top level of the board-power harness: Zynq UltraScale+ PS (block design ps_bd: board preset, pl_clk0,
// 95 EMIO GPIO), DUT clock generator, harness core and the design-specific DUT wrapper.
// The design parameters come from the generated package pwr_cfg (scripts/gen_cfg.py).
// The module has no ports: the PS uses dedicated pins and the PL drives no package pin.
//
// PS EMIO GPIO map (PS GPIO bank 3 = EMIO 0..31 outputs, bank 4 = EMIO 32..63 inputs):
//   gpio_o[0]     clk_en     enable the DUT clock (gating global buffer)
//   gpio_o[1]     rst        synchronous reset of the harness / DUT wrapper
//   gpio_o[2]     stim_en    run the stimulus
//   gpio_o[3]     freeze     rising edge: snapshot the counters (acknowledged in status bit 0)
//   gpio_o[4]     inject     self-test: invert bit 0 of the expected data
//   gpio_o[5]     mmcm_rst   reset of the MMCM
//   gpio_o[11:8]  sel        read word select
//   gpio_i[31:0]  loop-back of gpio_o[31:0] (lets the software check that the PL image is there)
//   gpio_i[63:32] read word: 0 status {dut_status[7:0], misc[7:0] (bit 8: MMCM locked), 4'h0, run, rst, fb_vld, ack}
//                 1/2 frames lo/hi   3/4 mismatches lo/hi   5 first mismatching frame   6/15 cycles lo/hi
//                 7 magic "PWR1"
//                 8 IN_W  9 OUT_W  10 LATENCY  11 FCLK_KHZ  12 N_IN  13 N_OUT  14 design id (4 ASCII characters)
`timescale 1ns / 1ps

module pwr_board_top;
	import pwr_cfg::*;

	uwire         pl_clk0;
	uwire [94:0]  gpio_o;
	uwire [94:0]  gpio_i;
	ps_bd_wrapper u_ps (
		.pl_clk0(pl_clk0),
		.gpio_o(gpio_o),
		.gpio_i(gpio_i)
	);

	uwire  a_clk_en   = gpio_o[0];
	uwire  a_rst      = gpio_o[1];
	uwire  a_stim_en  = gpio_o[2];
	uwire  a_freeze   = gpio_o[3];
	uwire  a_inject   = gpio_o[4];
	uwire  a_mmcm_rst = gpio_o[5];
	uwire [3:0]  a_sel = gpio_o[11:8];

	uwire  clk_dut;
	uwire  locked;
	pwr_clkgen #(
		.CLKIN_PERIOD_NS(MMCM_CLKIN_PERIOD_NS),
		.MULT(MMCM_MULT), .DIVCLK(MMCM_DIVCLK), .DIV0(MMCM_DIV0)
	) u_clk (
		.clk_in(pl_clk0),
		.a_mmcm_rst(a_mmcm_rst),
		.a_clk_en(a_clk_en),
		.clk_dut(clk_dut),
		.locked(locked)
	);

	uwire [31:0]       a_rdata;
	uwire              dut_rst;
	uwire [IN_W-1:0]   in_data;
	uwire              in_valid;
	uwire              in_ready;
	uwire [OUT_W-1:0]  out_data;
	uwire              out_valid;
	uwire              exp_restart;
	uwire [7:0]        dut_status;
	pwr_harness #(
		.IN_W(IN_W), .OUT_W(OUT_W), .N_IN(N_IN), .N_OUT(N_OUT),
		.IN_FILE(IN_FILE), .EXP_FILE(EXP_FILE), .ROM_STYLE(ROM_STYLE),
		.NULL_MODE(NULL_MODE), .LATENCY(LATENCY), .FCLK_KHZ(FCLK_KHZ), .DESIGN_ID(DESIGN_ID)
	) u_harness (
		.clk(clk_dut),
		.a_rst(a_rst), .a_stim_en(a_stim_en), .a_freeze(a_freeze), .a_inject(a_inject),
		.a_sel(a_sel), .a_misc({ 7'h00, locked }), .a_rdata(a_rdata),
		.dut_rst(dut_rst),
		.in_data(in_data), .in_valid(in_valid), .in_ready(in_ready),
		.out_data(out_data), .out_valid(out_valid), .exp_restart(exp_restart),
		.dut_status(dut_status)
	);

	dut_wrap #(.IN_W(IN_W), .OUT_W(OUT_W), .LATENCY(LATENCY)) u_dut (
		.clk(clk_dut), .rst(dut_rst),
		.in_data(in_data), .in_valid(in_valid), .in_ready(in_ready),
		.out_data(out_data), .out_valid(out_valid), .exp_restart(exp_restart),
		.status(dut_status)
	);

	assign	gpio_i[31: 0] = gpio_o[31:0];
	assign	gpio_i[63:32] = a_rdata;
	assign	gpio_i[94:64] = '0;

endmodule : pwr_board_top
