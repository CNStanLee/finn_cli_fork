// Copyright (C) 2026, Changhong Li
//
// DUT wrapper of a NULL build: the harness without a design, to measure what the harness alone contributes to
// "active minus idle". The table value of a design is delta(design) - delta(its null build).
//
//   - The stimulus runs as in the real build: the input bus ends at the pins of a module kept with DONT_TOUCH,
//     exactly where the design's input pins are in the real build, so that the stimulus ROM and its registers are
//     neither removed nor restructured. Behind each pin is one input of an all-zero LUT (pwr_null_sink): a load
//     that never toggles. No register of a design is driven.
//   - The handshake has the rate of the real design (pwr_cfg): MODE 0 one beat per cycle, out_valid after LATENCY
//     cycles (the same delay line as in the real wrapper); MODE 1 one input beat accepted every NULL_IN_PERIOD
//     cycles and one output beat for it LATENCY cycles later; MODE 2 no input, one output beat every
//     NULL_OUT_PERIOD cycles while the stimulus is enabled, expected sequence restarted with every enable.
//   - The checker gets its data from the expected ROM itself (pwr_harness, NULL_MODE): out_data is not used.
`timescale 1ns / 1ps

// Where the design's input pins are in the real build: one LUT input per bit of the input bus. The LUTs hold all
// zeros, so nothing behind their inputs ever toggles; they are there because an empty module would be a black box.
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
	parameter int unsigned  IN_W    = 128,
	parameter int unsigned  OUT_W   = 65,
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
	import pwr_cfg::MODE;
	import pwr_cfg::NULL_IN_PERIOD;
	import pwr_cfg::NULL_IN_PERIOD2;
	import pwr_cfg::NULL_OUT_PERIOD;

	(* DONT_TOUCH = "yes" *)
	pwr_null_sink #(.W(IN_W)) dut (.d(in_data));

	assign	out_data = '0;
	assign	status   = 8'h00;

	if(MODE == 2) begin : genSelfRun
		localparam int unsigned  P = NULL_OUT_PERIOD > 1? NULL_OUT_PERIOD : 2;
		uwire  run = !rst && in_valid;
		logic [$clog2(P)-1:0]  Cnt = 0;
		logic  Vld = 0;
		always_ff @(posedge clk) begin
			Vld <= 0;
			if(!run)  Cnt <= 0;
			else if(Cnt == P-1) begin
				Cnt <= 0;
				Vld <= 1;
			end
			else  Cnt <= Cnt + 1;
		end
		assign	in_ready    = 1'b1;
		assign	out_valid   = Vld;
		assign	exp_restart = !run;
	end : genSelfRun
	else begin : genFed
		uwire  fire = in_valid && in_ready;
		if(MODE == 1 && (NULL_IN_PERIOD > 1 || NULL_IN_PERIOD2 > 2)) begin : genRate
			// one beat every NULL_IN_PERIOD cycles, or two beats every NULL_IN_PERIOD2 cycles (odd totals: the two
			// gaps alternate, e.g. 21 -> 10, 11)
			localparam int unsigned  P2 = NULL_IN_PERIOD2 > 2? NULL_IN_PERIOD2 : 2 * NULL_IN_PERIOD;
			localparam int unsigned  PA = P2 / 2;
			localparam int unsigned  PB = P2 - PA;
			logic [$clog2(PB+1)-1:0]  Cnt = 0;
			logic  Rdy = 0;
			logic  Sel = 0;
			always_ff @(posedge clk) begin
				if(rst) begin
					Cnt <= 0;
					Rdy <= 0;
					Sel <= 0;
				end
				else if(Rdy) begin
					if(in_valid) begin
						Rdy <= 0;
						Sel <= !Sel;
					end
				end
				else if(Cnt == (Sel? PB : PA) - 2) begin
					Cnt <= 0;
					Rdy <= 1;
				end
				else  Cnt <= Cnt + 1;
			end
			assign	in_ready = Rdy;
		end : genRate
		else begin : genEvery
			assign	in_ready = 1'b1;
		end : genEvery
		pwr_vdelay #(.N(LATENCY)) vdelay (.clk(clk), .d(fire), .q(out_valid));
		assign	exp_restart = 1'b0;
	end : genFed

endmodule : dut_wrap
