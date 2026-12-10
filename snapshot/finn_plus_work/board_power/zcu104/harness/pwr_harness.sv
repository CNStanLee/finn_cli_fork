// Copyright (C) 2026, Changhong Li
//
// Board-power harness core: stimulus ROM -> DUT wrapper -> checker, all in the (gated) DUT clock domain.
//
//   stimulus  N_IN real input beats in a ROM, presented cyclically over a ready/valid interface. While the stimulus is
//             disabled the pipeline is frozen, so that the DUT input is static and in_valid is low ("clock only").
//   checker   every beat flagged by out_valid is compared with the next entry of the expected ROM (N_OUT entries,
//             cyclic). `frames` counts the checked beats, `mism` the beats that differ, `cycles` the clock cycles
//             during which the stimulus was enabled (clock frequency and throughput on the board, whatever the
//             frame rate of the design is).
//   PS side   four asynchronous control levels (reset, stimulus enable, freeze, error injection), each through a
//             three-flop synchroniser, and a 32-bit read port selected by a_sel. A rising edge of `freeze` copies the
//             counters into snapshot registers and is acknowledged in the status word; the PS reads the snapshot only
//             after the acknowledge, when every bit of it is static. Nothing else crosses the domain.
//
// The DUT wrapper (one small file per design, see designs/<name>/dut_wrap.sv) adapts the design to
//   in_data/in_valid/in_ready  and  out_data/out_valid.
// A free-running pipeline ties in_ready high and delays in_valid by its latency; an AXI-stream design connects the
// handshakes directly (the checker is always ready). A design that restarts its output sequence by itself (a
// processor that is reset between runs) raises exp_restart: the beats after that cycle are compared with the
// expected sequence from its first entry again.
//
// Reset: synchronous; hold it for at least LATENCY + 16 clock cycles so that beats in flight have drained.
//
// NULL_MODE (null builds, to measure the power of the harness alone): there is no design; the checker takes the
// expected data itself in place of the design's output, so that its registers, compare tree and counters toggle
// exactly as they do behind the real design (and never report a mismatch, except with error injection).
`timescale 1ns / 1ps

module pwr_harness #(
	parameter int unsigned  IN_W      = 128,
	parameter int unsigned  OUT_W     = 65,
	parameter int unsigned  N_IN      = 256,            // input beats in the stimulus ROM
	parameter int unsigned  N_OUT     = 256,            // output beats in the expected ROM
	parameter               IN_FILE   = "in.mem",       // $readmemh, one beat per line
	parameter               EXP_FILE  = "out.mem",
	parameter               ROM_STYLE = "distributed",  // "distributed" | "block"
	parameter int unsigned  CNT_W     = 48,             // 33..64
	parameter bit           NULL_MODE = 0,              // harness without design, see above
	// read back by the PS only
	parameter int unsigned  LATENCY   = 0,
	parameter int unsigned  FCLK_KHZ  = 0,
	parameter logic [31:0]  DESIGN_ID = 32'h0
)(
	input  logic  clk,

	// PS side: asynchronous to clk
	input  logic         a_rst,       // synchronous reset of the harness (and dut_rst)
	input  logic         a_stim_en,   // run the stimulus
	input  logic         a_freeze,    // rising edge: snapshot the counters
	input  logic         a_inject,    // self-test: invert bit 0 of every expected beat
	input  logic [ 3:0]  a_sel,       // read word select
	input  logic [ 7:0]  a_misc,      // status bits of the top level (bit 0: MMCM locked)
	output logic [31:0]  a_rdata,

	// DUT wrapper side
	output logic              dut_rst,
	output logic [IN_W-1:0]   in_data,
	output logic              in_valid,
	input  logic              in_ready,
	input  logic [OUT_W-1:0]  out_data,
	input  logic              out_valid,
	input  logic              exp_restart, // the beats after this cycle start again at the first expected beat
	input  logic [7:0]        dut_status   // levels, design specific (e.g. trap); read by the PS as they are
);
	localparam logic [31:0]  MAGIC = 32'h5057_5231;   // "PWR1"
	localparam int unsigned  AW_I = N_IN  > 1? $clog2(N_IN)  : 1;
	localparam int unsigned  AW_O = N_OUT > 1? $clog2(N_OUT) : 1;

	//-----------------------------------------------------------------------
	// Control synchronisers
	uwire  rst_s, stim_s, freeze_s, inject_s;
	pwr_sync sync_rst   (.clk, .d(a_rst),     .q(rst_s));
	pwr_sync sync_stim  (.clk, .d(a_stim_en), .q(stim_s));
	pwr_sync sync_freeze(.clk, .d(a_freeze),  .q(freeze_s));
	pwr_sync sync_inject(.clk, .d(a_inject),  .q(inject_s));

	logic  rst_q = 1;
	logic  run_q = 0;
	logic  inj_q = 0;
	always_ff @(posedge clk) begin
		rst_q <= rst_s;
		run_q <= stim_s && !rst_s;
		inj_q <= inject_s;
	end
	assign	dut_rst = rst_q;

	//-----------------------------------------------------------------------
	// Stimulus: address counter -> ROM register -> output register, stalled as a whole
	(* rom_style = ROM_STYLE *)
	logic [IN_W-1:0]  RomIn[N_IN];
	initial $readmemh(IN_FILE, RomIn);

	(* max_fanout = 64 *)
	logic [AW_I-1:0]  idx = '0;
	logic [IN_W-1:0]  in_b = '0;
	logic [IN_W-1:0]  in_c = '0;
	logic  vld_b = 0;
	logic  vld_c = 0;
	uwire  adv = run_q && (in_ready || !vld_c);
	always_ff @(posedge clk) begin
		if(rst_q) begin
			idx   <= '0;
			vld_b <= 0;
			vld_c <= 0;
		end
		else if(adv) begin
			idx   <= (idx == N_IN-1)? '0 : idx + 1;
			vld_b <= 1;
			vld_c <= vld_b;
		end
		if(adv) begin
			in_b <= RomIn[idx];
			in_c <= in_b;
		end
	end
	assign	in_data  = in_c;
	assign	in_valid = vld_c && run_q;

	//-----------------------------------------------------------------------
	// Checker: expected ROM read alongside the DUT output, compare in 12-bit chunks, count
	(* rom_style = ROM_STYLE *)
	logic [OUT_W-1:0]  RomExp[N_OUT];
	initial $readmemh(EXP_FILE, RomExp);

	localparam int unsigned  CH  = 12;
	localparam int unsigned  NCH = (OUT_W + CH - 1) / CH;

	(* max_fanout = 64 *)
	logic [AW_O-1:0]   eidx = '0;
	uwire [OUT_W-1:0]  out1;
	uwire [OUT_W-1:0]  exp1;
	if(!NULL_MODE) begin : genReal
		logic [OUT_W-1:0]  Out1 = '0;
		logic [OUT_W-1:0]  Exp1 = '0;
		always_ff @(posedge clk) begin
			Out1 <= out_data;
			Exp1 <= RomExp[eidx];
		end
		assign	out1 = Out1;
		assign	exp1 = Exp1;
	end : genReal
	else begin : genNull
		// two register sets behind the same ROM; DONT_TOUCH keeps them apart (they would be merged as equivalent
		// and the compare tree removed with them)
		(* DONT_TOUCH = "yes" *)
		logic [OUT_W-1:0]  Out1 = '0;
		(* DONT_TOUCH = "yes" *)
		logic [OUT_W-1:0]  Exp1 = '0;
		always_ff @(posedge clk) begin
			Out1 <= RomExp[eidx];
			Exp1 <= RomExp[eidx];
		end
		assign	out1 = Out1;
		assign	exp1 = Exp1;
	end : genNull
	logic  vld1 = 0;
	always_ff @(posedge clk) begin
		if(rst_q)  vld1 <= 0;
		else       vld1 <= out_valid;
		if(rst_q || exp_restart)  eidx <= '0;
		else if(out_valid)        eidx <= (eidx == N_OUT-1)? '0 : eidx + 1;
	end

	logic [NCH*CH-1:0]  diff1;
	always_comb begin
		diff1 = '0;
		diff1[OUT_W-1:0] = out1 ^ exp1;
		diff1[0] = diff1[0] ^ inj_q;
	end
	logic [NCH-1:0]  neq2 = '0;
	logic  vld2 = 0;
	logic  vld3 = 0;
	logic  bad3 = 0;
	always_ff @(posedge clk) begin
		for(int unsigned  c = 0; c < NCH; c++)  neq2[c] <= |diff1[c*CH+:CH];
		vld2 <= vld1;
		vld3 <= vld2;
		bad3 <= vld2 && |neq2;
	end

	logic [CNT_W-1:0]  frames = '0;
	logic [CNT_W-1:0]  mism   = '0;
	logic [CNT_W-1:0]  cycles = '0;      // clock cycles with the stimulus enabled
	logic              fb_vld = 0;       // a mismatch has been seen
	logic [31:0]       fb_frame = '0;    // index (frame count, low 32 bits) of the first mismatching beat
	always_ff @(posedge clk) begin
		if(rst_q) begin
			frames <= '0;
			mism   <= '0;
			cycles <= '0;
			fb_vld <= 0;
		end
		else begin
			if(run_q) cycles <= cycles + 1;
			if(vld3)  frames <= frames + 1;
			if(bad3)  mism   <= mism + 1;
			if(bad3 && !fb_vld) begin
				fb_vld   <= 1;
				fb_frame <= frames[31:0];
			end
		end
	end

	//-----------------------------------------------------------------------
	// Snapshot on the rising edge of freeze, acknowledged one cycle later
	logic  frz_d = 0;
	logic  ack   = 0;
	logic [CNT_W-1:0]  s_frames = '0;
	logic [CNT_W-1:0]  s_mism   = '0;
	logic [CNT_W-1:0]  s_cycles = '0;
	logic              s_fb_vld = 0;
	always_ff @(posedge clk) begin
		frz_d <= freeze_s;
		ack   <= frz_d;
		if(freeze_s && !frz_d) begin
			s_frames <= frames;
			s_mism   <= mism;
			s_cycles <= cycles;
			s_fb_vld <= fb_vld;
		end
	end

	//-----------------------------------------------------------------------
	// Read port: static words (snapshot, constants) and single status bits; read asynchronously by the PS
	uwire [63:0]  s_frames64 = 64'(s_frames);
	uwire [63:0]  s_mism64   = 64'(s_mism);
	uwire [63:0]  s_cycles64 = 64'(s_cycles);
	always_comb begin
		unique case(a_sel)
		4'd0:    a_rdata = { 8'h00, dut_status, a_misc, 4'h0, run_q, rst_q, s_fb_vld, ack };
		4'd1:    a_rdata = s_frames64[31: 0];
		4'd2:    a_rdata = s_frames64[63:32];
		4'd3:    a_rdata = s_mism64[31: 0];
		4'd4:    a_rdata = s_mism64[63:32];
		4'd5:    a_rdata = fb_frame;           // valid when status bit 1 is set; written once
		4'd6:    a_rdata = s_cycles64[31: 0];
		4'd15:   a_rdata = s_cycles64[63:32];
		4'd7:    a_rdata = MAGIC;
		4'd8:    a_rdata = IN_W;
		4'd9:    a_rdata = OUT_W;
		4'd10:   a_rdata = LATENCY;
		4'd11:   a_rdata = FCLK_KHZ;
		4'd12:   a_rdata = N_IN;
		4'd13:   a_rdata = N_OUT;
		4'd14:   a_rdata = DESIGN_ID;
		default: a_rdata = '0;
		endcase
	end

endmodule : pwr_harness
