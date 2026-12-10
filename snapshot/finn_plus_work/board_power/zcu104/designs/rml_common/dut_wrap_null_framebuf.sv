// Copyright (C) 2026, Changhong Li
//
// DUT wrapper of the null builds rml_finn_null and rml_ours_null: the harness without the design, to measure what the
// harness contributes (harness/dut_wrap_null.sv gives one output beat per input beat; these designs work in frames),
// with the frame buffer and pacer of the real builds (designs/rml_common/rml_framebuf.sv) in front:
//   - the harness stimulus goes into the frame buffer; whole frames come out, one every 2304 cycles, into a module
//     kept with DONT_TOUCH (pwr_null_sink, all-zero LUTs) where the design's input pins are in the real build;
//   - output: 24 beats per frame, one every 48 cycles, starting after the last beat of a frame left the buffer (the
//     checker takes the expected data itself, NULL_MODE of pwr_harness; only out_valid is used).
`timescale 1ns / 1ps

module pwr_null_sink #(
	parameter int unsigned  W = 1
)(
	input logic [W-1:0]  d
);
	localparam int unsigned  N = (W + 5) / 6;
	uwire [6*N-1:0]  dp = d;   // zero-extended
	for(genvar  i = 0; i < N; i++) begin : genLoad
		(* DONT_TOUCH = "yes" *)
		LUT6 #(.INIT(64'h0)) load (
			.I0(dp[6*i]), .I1(dp[6*i+1]), .I2(dp[6*i+2]), .I3(dp[6*i+3]), .I4(dp[6*i+4]), .I5(dp[6*i+5]),
			.O()
		);
	end : genLoad
endmodule : pwr_null_sink

module dut_wrap #(
	parameter int unsigned  IN_W    = 32,
	parameter int unsigned  OUT_W   = 8,
	parameter int unsigned  LATENCY = 10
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
	localparam int unsigned  FRAME_IN      = 2048;
	localparam int unsigned  OUT_PER_FRAME = 24;
	localparam int unsigned  OUT_GAP       = 48;

	assign	out_data    = '0;
	assign	status      = 8'h00;
	assign	exp_restart = 1'b0;

	uwire [IN_W-1:0]  f_data;
	uwire  f_valid;
	rml_framebuf #(.W(IN_W), .FRAME_IN(FRAME_IN), .PACE(2304)) framebuf (
		.clk, .rst,
		.s_data(in_data), .s_valid(in_valid), .s_ready(in_ready),
		.m_data(f_data), .m_valid(f_valid), .m_ready(1'b1)
	);

	(* DONT_TOUCH = "yes" *)
	pwr_null_sink #(.W(IN_W)) dut (.d(f_data));

	logic [$clog2(FRAME_IN)-1:0]  Beats = 0;
	logic [$clog2(OUT_PER_FRAME+1)-1:0]  OutCnt = 0;
	logic [$clog2(OUT_GAP)-1:0]          Gap    = 0;
	logic  Vld = 0;
	always_ff @(posedge clk) begin
		if(rst) begin
			Beats  <= 0;
			OutCnt <= 0;
			Gap    <= 0;
			Vld    <= 0;
		end
		else begin
			Vld <= 0;
			if(f_valid)  Beats <= Beats == FRAME_IN-1? 0 : Beats + 1;
			if(f_valid && Beats == FRAME_IN-1) begin
				OutCnt <= OUT_PER_FRAME;
				Gap    <= 0;
			end
			else if(OutCnt != 0) begin
				if(Gap == 0) begin
					Vld    <= 1;
					OutCnt <= OutCnt - 1;
					Gap    <= OUT_GAP - 1;
				end
				else  Gap <= Gap - 1;
			end
		end
	end
	assign	out_valid = Vld;

endmodule : dut_wrap
