// Copyright (C) 2026, Changhong Li
//
// Stand-alone simulation of a RadioML stitched IP (finn_design_wrapper): the N_IN input beats of IN_FILE are
// offered back to back, PASSES times, whenever the design is ready (tvalid high from the first beat on); the output
// is always ready. Every output beat is written to OUT_FILE as "<beat index> <cycle> <hex data>"; the input
// acceptance of the first beat of each frame (FRAME_BEATS beats) is written as "IN <frame> <cycle>".
// FRAME_PERIOD > 0 paces the input: frame k is offered from cycle k * FRAME_PERIOD on.
`timescale 1ns / 1ps
module tb_stitched;
	parameter  IN_FILE  = "in.mem";
	parameter  OUT_FILE = "out.txt";
	parameter int  N_IN = 8192;
	parameter int  FRAME_BEATS = 2048;
	parameter int  PASSES = 2;
	parameter int  OUT_PER_FRAME = 24;
	parameter int  MAX_CYCLES = 200000;
	parameter int  FRAME_PERIOD = 0;   // > 0: frame k is not offered before cycle k * FRAME_PERIOD (paced input)

	logic  clk = 0;
	always #2.5 clk = !clk;
	logic  rst_n = 0;
	logic [31:0]  rom[N_IN];
	initial $readmemh(IN_FILE, rom);

	logic [31:0]  s_data;
	logic  s_valid, s_ready;
	logic [7:0]  m_data;
	logic  m_valid;
	finn_design_wrapper dut (
		.ap_clk(clk), .ap_rst_n(rst_n),
		.s_axis_0_tdata(s_data), .s_axis_0_tvalid(s_valid), .s_axis_0_tready(s_ready),
		.m_axis_0_tdata(m_data), .m_axis_0_tvalid(m_valid), .m_axis_0_tready(1'b1),
		.sim_finish(1'b0)
	);

	int  idx = 0;
	int  nout = 0;
	int  cyc = 0;
	int  fd;
	localparam int  TOTAL_IN  = N_IN * PASSES;
	localparam int  TOTAL_OUT = N_IN / FRAME_BEATS * OUT_PER_FRAME * PASSES;
	assign	s_valid = rst_n && idx < TOTAL_IN && (FRAME_PERIOD == 0 || cyc >= (idx / FRAME_BEATS) * FRAME_PERIOD);
	assign	s_data  = rom[idx % N_IN];
	initial begin
		fd = $fopen(OUT_FILE, "w");
		repeat(32) @(posedge clk);
		rst_n <= 1;
	end
	always @(posedge clk) begin
		if(rst_n)  cyc <= cyc + 1;
		if(s_valid && s_ready) begin
			if(idx % FRAME_BEATS == 0)  $fdisplay(fd, "IN %0d %0d", idx / FRAME_BEATS, cyc);
			idx <= idx + 1;
		end
		if(rst_n && m_valid) begin
			$fdisplay(fd, "%0d %0d %02x", nout, cyc, m_data);
			nout <= nout + 1;
			if(nout + 1 == TOTAL_OUT) begin
				$fdisplay(fd, "DONE %0d %0d", nout + 1, cyc);
				$fclose(fd);
				$display("TB_STITCHED DONE outputs=%0d cycles=%0d", nout + 1, cyc);
				$finish;
			end
		end
		if(cyc == MAX_CYCLES) begin
			$fdisplay(fd, "TIMEOUT %0d %0d", nout, cyc);
			$fclose(fd);
			$display("TB_STITCHED TIMEOUT outputs=%0d", nout);
			$finish;
		end
	end
endmodule
