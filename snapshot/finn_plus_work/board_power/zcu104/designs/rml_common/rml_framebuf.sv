// Copyright (C) 2026, Changhong Li
//
// Frame buffer and pacer in front of the RadioML transformer rml_finn (and its null build): whole frames only, at a
// fixed frame rate.
//   - The harness stimulus is written into a FIFO of two frames (2 x FRAME_IN beats, block RAM, xpm_fifo_sync).
//   - A frame is passed on only when it is complete in the FIFO, its beats back to back (as far as the design takes
//     them), and no earlier than PACE cycles after the first beat of the previous frame.
// Why: the dense build (pareto/rml/build_dense) loses results in its SIMD = 96 / 384 MVAUs whenever their output is
// back-pressured (FINN mvu_vvu_axi.sv sizes the output queue for one result less than mvu.sv has in flight), and the
// results then depend on the timing inside the frame. With whole frames at a fixed rate every frame sees the same
// timing, so the results are reproducible (the RTL simulation gives the same values for every repetition of a
// frame), whenever the harness stops and restarts its stimulus. PACE = 2304 is the frame interval of the design in
// steady state, so the throughput is not reduced.
`timescale 1ns / 1ps

module rml_framebuf #(
	parameter int unsigned  W        = 32,
	parameter int unsigned  FRAME_IN = 2048,
	parameter int unsigned  PACE     = 2304
)(
	input  logic  clk,
	input  logic  rst,
	// from the harness
	input  logic [W-1:0]  s_data,
	input  logic          s_valid,
	output logic          s_ready,
	// to the design
	output logic [W-1:0]  m_data,
	output logic          m_valid,
	input  logic          m_ready
);
	localparam int unsigned  DEPTH = 2 * FRAME_IN;

	uwire  full, empty, wr_busy, rd_busy;
	uwire  wr_en = s_valid && s_ready;
	uwire  rd_en = m_valid && m_ready;
	assign	s_ready = !full && !wr_busy;

	xpm_fifo_sync #(
		.FIFO_MEMORY_TYPE("block"), .FIFO_WRITE_DEPTH(DEPTH), .WRITE_DATA_WIDTH(W), .READ_DATA_WIDTH(W),
		.READ_MODE("fwft"), .FIFO_READ_LATENCY(0), .USE_ADV_FEATURES("0000"), .ECC_MODE("no_ecc"),
		.DOUT_RESET_VALUE("0"), .FULL_RESET_VALUE(0), .WAKEUP_TIME(0), .SIM_ASSERT_CHK(0),
		.RD_DATA_COUNT_WIDTH($clog2(DEPTH)+1), .WR_DATA_COUNT_WIDTH($clog2(DEPTH)+1), .PROG_FULL_THRESH(10), .PROG_EMPTY_THRESH(10)
	) fifo (
		.wr_clk(clk), .rst(rst),
		.din(s_data), .wr_en(wr_en), .full(full), .wr_rst_busy(wr_busy),
		.dout(m_data), .rd_en(rd_en), .empty(empty), .rd_rst_busy(rd_busy),
		.sleep(1'b0), .injectsbiterr(1'b0), .injectdbiterr(1'b0),
		.overflow(), .prog_full(), .wr_data_count(), .almost_full(), .wr_ack(),
		.underflow(), .prog_empty(), .rd_data_count(), .almost_empty(), .data_valid(),
		.sbiterr(), .dbiterr()
	);

	// complete frames in the FIFO that have not been started
	logic [$clog2(FRAME_IN)-1:0]  WrBeats = 0;
	logic [1:0]  Ready = 0;
	// sending: beats of the current frame passed on; pacing: cycles since the start of the current frame
	logic  Send = 0;
	logic [$clog2(FRAME_IN)-1:0]  RdBeats = 0;
	logic [$clog2(PACE+1)-1:0]    Cyc = PACE;
	uwire  wr_last = wr_en && WrBeats == FRAME_IN-1;
	uwire  start   = !Send && Ready != 0 && Cyc >= PACE - 1;
	always_ff @(posedge clk) begin
		if(rst) begin
			WrBeats <= 0;
			Ready   <= 0;
			Send    <= 0;
			RdBeats <= 0;
			Cyc     <= PACE;
		end
		else begin
			if(wr_en)  WrBeats <= wr_last? 0 : WrBeats + 1;
			Ready <= Ready + wr_last - start;
			if(start) begin
				Send <= 1;
				Cyc  <= 0;
			end
			else if(Cyc < PACE)  Cyc <= Cyc + 1;
			if(rd_en) begin
				RdBeats <= RdBeats == FRAME_IN-1? 0 : RdBeats + 1;
				if(RdBeats == FRAME_IN-1)  Send <= 0;
			end
		end
	end
	assign	m_valid = Send && !empty && !rd_busy;

endmodule : rml_framebuf
