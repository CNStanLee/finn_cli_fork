/******************************************************************************
 * Copyright (C) 2026, Changhong Li
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 *  1. Redistributions of source code must retain the above copyright notice,
 *     this list of conditions and the following disclaimer.
 *
 *  2. Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions and the following disclaimer in the
 *     documentation and/or other materials provided with the distribution.
 *
 *  3. Neither the name of the copyright holder nor the names of its
 *     contributors may be used to endorse or promote products derived from
 *     this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION). HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
 * OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
 * ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * @brief	Testbench for the sparse MVU mvu_sfcsr_axi.
 * @details
 *	Each instance draws a random weight matrix of a given density, converts
 *	it into SF-CSR beats and replays them on the weight stream like a
 *	memstream would. Random input vectors are driven with random tvalid and
 *	tready patterns on all three streams, and every output beat is compared
 *	with the dense matrix-vector product. A reset in the middle of the
 *	traffic checks that the unit recovers, and the last round measures the
 *	cycles per input vector without any back-pressure, which have to equal
 *	the larger of SF and the number of weight beats.
 *
 *	Run with:
 *	  xvlog -sv ../mvu_sfcsr_axi.sv mvu_sfcsr_axi_tb.sv && xelab mvu_sfcsr_axi_tb -s sim && xsim sim -R
 *****************************************************************************/

module mvu_sfcsr_axi_tb;

	logic  clk = 0;
	always #5 clk = !clk;

	// folded, signed weights, unsigned activations: the common case
	tb_instance #(.MW(16), .MH(8), .PE(2), .SIMD(4), .AW(4), .WW(4), .SA(0), .SW(1), .DENSITY(20), .SEED(11)) i_folded (.clk);
	// fully folded: a single slot, no adder tree
	tb_instance #(.MW(12), .MH(6), .PE(1), .SIMD(1), .AW(3), .WW(5), .SA(1), .SW(1), .DENSITY(30), .SEED(22)) i_serial (.clk);
	// a single input word and a single row group
	tb_instance #(.MW(6), .MH(4), .PE(4), .SIMD(6), .AW(2), .WW(3), .SA(0), .SW(1), .DENSITY(50), .SEED(33)) i_unfolded (.clk);
	// odd number of lanes, unsigned weights
	tb_instance #(.MW(15), .MH(9), .PE(3), .SIMD(5), .AW(4), .WW(2), .SA(1), .SW(0), .DENSITY(40), .SEED(44)) i_odd (.clk);
	// very sparse with empty row groups, more input words than weight beats
	tb_instance #(.MW(64), .MH(8), .PE(4), .SIMD(4), .AW(4), .WW(4), .SA(0), .SW(1), .DENSITY(3), .SEED(55)) i_sparse (.clk);
	// no zeros at all: as many beats as the dense schedule
	tb_instance #(.MW(8), .MH(4), .PE(2), .SIMD(2), .AW(4), .WW(4), .SA(1), .SW(1), .DENSITY(100), .SEED(66)) i_dense (.clk);
	// all zeros: one empty beat per row group
	tb_instance #(.MW(8), .MH(4), .PE(1), .SIMD(4), .AW(4), .WW(4), .SA(0), .SW(1), .DENSITY(0), .SEED(77)) i_zero (.clk);
	// wide datapath
	tb_instance #(.MW(32), .MH(4), .PE(2), .SIMD(16), .AW(8), .WW(8), .SA(1), .SW(1), .DENSITY(15), .SEED(88)) i_wide (.clk);
	// bipolar activations: a single bit standing for -1 or +1
	tb_instance #(.MW(24), .MH(8), .PE(2), .SIMD(4), .AW(1), .WW(3), .SA(0), .SW(1), .BA(1), .DENSITY(20), .SEED(99)) i_bipolar (.clk);
	// more slots per lane than one copy of its activation memory serves: copies of 8, 8 and 4 slots
	tb_instance #(.MW(12), .MH(40), .PE(20), .SIMD(2), .AW(3), .WW(3), .SA(0), .SW(1), .DENSITY(25), .SEED(111)) i_manype (.clk);
	// regrouped rows: the results are put back into the order of the output words
	tb_instance #(.MW(16), .MH(24), .PE(4), .SIMD(4), .AW(4), .WW(4), .SA(0), .SW(1), .RG(1), .DENSITY(20), .SEED(122)) i_regroup (.clk);
	// regrouped rows of few and uneven beats: more output words than beats of a row group
	tb_instance #(.MW(8), .MH(64), .PE(2), .SIMD(2), .AW(3), .WW(3), .SA(1), .SW(1), .RG(1), .DENSITY(8), .SEED(133)) i_regroup_sparse (.clk);
	// regrouping with a single row group and with a single position
	tb_instance #(.MW(12), .MH(4), .PE(4), .SIMD(3), .AW(4), .WW(4), .SA(0), .SW(1), .RG(1), .DENSITY(40), .SEED(144)) i_regroup_one (.clk);
	tb_instance #(.MW(12), .MH(6), .PE(1), .SIMD(2), .AW(4), .WW(4), .SA(0), .SW(0), .RG(1), .DENSITY(40), .SEED(155)) i_regroup_serial (.clk);
	// regrouping with many input words per output word: two banks for the results
	tb_instance #(.MW(64), .MH(8), .PE(4), .SIMD(2), .AW(4), .WW(4), .SA(0), .SW(1), .RG(1), .DENSITY(30), .SEED(166)) i_regroup_two_banks (.clk);
	// indices within windows: 1 of every 4 input words of a slot (1:4 along the lanes), 2-bit indices instead of 4
	tb_instance #(.MW(64), .MH(8), .PE(2), .SIMD(4), .AW(4), .WW(4), .SA(0), .SW(1), .WIN(4), .WINB(1), .DENSITY(100), .SEED(177)) i_window (.clk);
	// windows of 12 words, not a power of two, 3 beats each; some slots padded
	tb_instance #(.MW(48), .MH(8), .PE(4), .SIMD(2), .AW(3), .WW(3), .SA(1), .SW(1), .WIN(12), .WINB(3), .DENSITY(80), .SEED(188)) i_window_odd (.clk);
	// a single window: a fixed number of beats per row group
	tb_instance #(.MW(16), .MH(6), .PE(3), .SIMD(4), .AW(4), .WW(4), .SA(0), .SW(1), .WIN(4), .WINB(2), .DENSITY(90), .SEED(199)) i_window_one (.clk);
	// windows of a single word, one input word per beat: the index carries nothing
	tb_instance #(.MW(12), .MH(4), .PE(2), .SIMD(3), .AW(4), .WW(4), .SA(0), .SW(1), .WIN(1), .WINB(1), .DENSITY(70), .SEED(211)) i_window_word (.clk);
	// windows with regrouped rows and bipolar activations
	tb_instance #(.MW(64), .MH(16), .PE(4), .SIMD(4), .AW(1), .WW(3), .SA(0), .SW(1), .BA(1), .RG(1), .WIN(8), .WINB(2), .DENSITY(85), .SEED(222)) i_window_regroup (.clk);
	// reordered inputs, as for 1:4 weights of stride 12 at SIMD=36: blocks of 12 lanes within windows of 4 words
	tb_instance #(.MW(288), .MH(4), .PE(2), .SIMD(36), .AW(3), .WW(3), .SA(0), .SW(1), .WIN(4), .WINB(1), .DENSITY(90), .RS(12), .RWORDS(4), .SEED(233)) i_reorder (.clk);
	// reordered inputs: lanes one by one (a transpose of each window), signed activations, no windows, regrouped rows
	tb_instance #(.MW(24), .MH(8), .PE(4), .SIMD(4), .AW(4), .WW(4), .SA(1), .SW(1), .RG(1), .DENSITY(30), .RS(1), .RWORDS(3), .SEED(244)) i_reorder_lanes (.clk);
	// reordering with a single block per word and with a window of the whole input vector: the order stays as it is
	tb_instance #(.MW(16), .MH(4), .PE(2), .SIMD(4), .AW(4), .WW(4), .SA(0), .SW(1), .DENSITY(40), .RS(4), .RWORDS(4), .SEED(255)) i_reorder_identity (.clk);
	// reordering with windows of a single word: blocks of 2 lanes keep their place
	tb_instance #(.MW(12), .MH(6), .PE(3), .SIMD(6), .AW(2), .WW(3), .SA(0), .SW(1), .DENSITY(50), .RS(2), .RWORDS(1), .SEED(266)) i_reorder_one_word (.clk);

	// Watchdog: a unit that stops producing output would otherwise hang the simulation.
	// All instances are done after 2.5 ms.
	initial begin
		#10ms;
		$display("FAIL: mvu_sfcsr_axi_tb timed out");
		$finish;
	end

	initial begin
		wait(i_folded.done && i_serial.done && i_unfolded.done && i_odd.done && i_sparse.done && i_dense.done && i_zero.done && i_wide.done && i_bipolar.done && i_manype.done
			&& i_regroup.done && i_regroup_sparse.done && i_regroup_one.done && i_regroup_serial.done && i_regroup_two_banks.done
			&& i_window.done && i_window_odd.done && i_window_one.done && i_window_word.done && i_window_regroup.done
			&& i_reorder.done && i_reorder_lanes.done && i_reorder_identity.done && i_reorder_one_word.done);
		#20;
		if(i_folded.errors + i_serial.errors + i_unfolded.errors + i_odd.errors + i_sparse.errors + i_dense.errors + i_zero.errors + i_wide.errors + i_bipolar.errors + i_manype.errors
			+ i_regroup.errors + i_regroup_sparse.errors + i_regroup_one.errors + i_regroup_serial.errors + i_regroup_two_banks.errors
			+ i_window.errors + i_window_odd.errors + i_window_one.errors + i_window_word.errors + i_window_regroup.errors
			+ i_reorder.errors + i_reorder_lanes.errors + i_reorder_identity.errors + i_reorder_one_word.errors == 0)
			$display("PASS: mvu_sfcsr_axi_tb");
		else
			$display("FAIL: mvu_sfcsr_axi_tb");
		$finish;
	end

endmodule : mvu_sfcsr_axi_tb


module tb_instance #(
	int unsigned  MW,
	int unsigned  MH,
	int unsigned  PE,
	int unsigned  SIMD,
	int unsigned  AW,
	int unsigned  WW,
	bit  SA,
	bit  SW,
	bit  BA = 0,	// bipolar activations
	bit  RG = 0,	// regrouped rows: a row group computes rows of other output words
	int unsigned  WIN = 0,	// input words per window that the weights index within, 0: among all input words
	int unsigned  WINB = 1,	// with WIN: beats per window; no slot gets more weights in a window
	int unsigned  DENSITY,	// percentage of nonzero weights, with WIN: of the WINB weights of a slot in a window
	int unsigned  RS = 0,	// lanes per block of the input reordering, 0: none; the weights are those of the reordered inputs
	int unsigned  RWORDS = 1,	// with RS: input words per window of the input reordering
	int unsigned  SEED,
	int unsigned  VECTORS = 200
)(
	input	logic  clk
);
	localparam int unsigned  SF = MW/SIMD;
	localparam int unsigned  NF = MH/PE;
	localparam int unsigned  IDX_RANGE = WIN > 0? WIN : SF;
	localparam int unsigned  SFW = IDX_RANGE > 1? $clog2(IDX_RANGE) : 1;
	// wide enough for any sum of MW products
	localparam int unsigned  ACCU_WIDTH = AW + WW + $clog2(MW) + 2;
	localparam int unsigned  WSW = PE*SIMD*(WW + SFW) + 1;
	localparam int unsigned  WSW_BA = (WSW + 7)/8 * 8;
	localparam int unsigned  ISW = SIMD*AW;
	localparam int unsigned  ISW_BA = (ISW + 7)/8 * 8;
	localparam int unsigned  OSW = PE*ACCU_WIDTH;
	localparam int unsigned  OSW_BA = (OSW + 7)/8 * 8;
	// a slot holds at most SF weights per row group
	localparam int unsigned  MAX_BEATS = NF*SF;

	// With RG, every position gets its own pseudo-random order of the output
	// words: row group g computes row out_word(g, pe)*PE + pe at position pe.
	// The unit has to work for any such order, not only for the one that
	// takes the fewest beats.
	localparam int unsigned  OWW = NF > 1? $clog2(NF) : 1;
	typedef logic [NF*PE*OWW-1:0]  out_word_t;
	function automatic out_word_t shuffled_out_words();
		automatic out_word_t  res = '0;
		automatic int unsigned  state = SEED + 12345;
		for(int unsigned  pe = 0; pe < PE; pe++) begin
			automatic int unsigned  order[NF];
			for(int unsigned  g = 0; g < NF; g++)  order[g] = RG? g : g;
			if(RG) begin
				for(int unsigned  g = NF-1; g > 0; g--) begin
					automatic int unsigned  other, tmp;
					state = state * 1103515245 + 12345;
					other = (state >> 8) % (g + 1);
					tmp = order[g]; order[g] = order[other]; order[other] = tmp;
				end
			end
			for(int unsigned  g = 0; g < NF; g++)  res[(g*PE + pe)*OWW +: OWW] = order[g];
		end
		return res;
	endfunction
	localparam out_word_t  OUT_WORD = shuffled_out_words();

	//- Weights, their SF-CSR Beats and the Stimulus -------------------------
	int  seed = SEED;
	int  weights[MH][MW];
	logic [WSW-1:0]  beats[MAX_BEATS];
	int  num_beats = 0;
	int  inputs[VECTORS][MW];

	function automatic int rand_range(input int lo, input int hi);
		return lo + $unsigned($random(seed)) % (hi - lo + 1);
	endfunction

	function automatic int rand_weight();
		automatic int  w = 0;
		while(w == 0)  w = SW? rand_range(-(1 << (WW-1)), (1 << (WW-1)) - 1) : rand_range(1, (1 << WW) - 1);
		return w;
	endfunction

	function automatic void init_weights();
		for(int r = 0; r < MH; r++) begin
			for(int c = 0; c < MW; c++) begin
				weights[r][c] = ((WIN == 0) && ($unsigned($random(seed)) % 100 < DENSITY))? rand_weight() : 0;
			end
		end
		if(WIN > 0) begin
			// every slot: WINB of the input words of each window, of which DENSITY percent get a weight
			for(int r = 0; r < MH; r++) begin
				for(int lane = 0; lane < SIMD; lane++) begin
					for(int win = 0; win < SF/WIN; win++) begin
						automatic int  placed = 0;
						while(placed < WINB) begin
							automatic int  word = win*WIN + rand_range(0, WIN-1);
							if(weights[r][word*SIMD + lane] == 0) begin
								weights[r][word*SIMD + lane] = rand_weight();
								placed++;
							end
						end
					end
				end
			end
			for(int r = 0; r < MH; r++) begin
				for(int c = 0; c < MW; c++) begin
					if($unsigned($random(seed)) % 100 >= DENSITY)  weights[r][c] = 0;
				end
			end
		end
	endfunction

	// Every slot takes the nonzero weights of its row and lane in the order of
	// their columns; a row group has as many beats as its fullest slot, at
	// least one, and its final beat carries the last flag.
	// With windows, a row group has WINB beats for each of its windows, and the
	// weights of a slot in a window take those beats in the order of their
	// columns, indexed by their place in the window.
	function automatic void encode_windows();
		num_beats = 0;
		for(int g = 0; g < NF; g++) begin
			for(int t = 0; t < SF/WIN*WINB; t++)  beats[num_beats + t] = '0;
			for(int pe = 0; pe < PE; pe++) begin
				for(int lane = 0; lane < SIMD; lane++) begin
					for(int win = 0; win < SF/WIN; win++) begin
						automatic int  fill = 0;
						for(int i = 0; i < WIN; i++) begin
							automatic int  w = weights[OUT_WORD[(g*PE + pe)*OWW +: OWW]*PE + pe][(win*WIN + i)*SIMD + lane];
							if(w != 0) begin
								automatic int  slot = pe*SIMD + lane;
								automatic int  beat = num_beats + win*WINB + fill;
								beats[beat][slot*WW +: WW] = w;
								beats[beat][PE*SIMD*WW + slot*SFW +: SFW] = i;
								fill++;
							end
						end
					end
				end
			end
			num_beats += SF/WIN*WINB;
			beats[num_beats - 1][WSW-1] = 1;
		end
	endfunction

	function automatic void encode_sfcsr();
		if(WIN > 0) begin
			encode_windows();
			return;
		end
		num_beats = 0;
		for(int g = 0; g < NF; g++) begin
			automatic int  fill[PE][SIMD];
			automatic int  group_beats = 1;
			for(int t = 0; t < SF; t++)  beats[num_beats + t] = '0;
			for(int pe = 0; pe < PE; pe++) begin
				for(int lane = 0; lane < SIMD; lane++) begin
					fill[pe][lane] = 0;
					for(int word = 0; word < SF; word++) begin
						automatic int  w = weights[OUT_WORD[(g*PE + pe)*OWW +: OWW]*PE + pe][word*SIMD + lane];
						if(w != 0) begin
							automatic int  slot = pe*SIMD + lane;
							automatic int  beat = num_beats + fill[pe][lane];
							beats[beat][slot*WW +: WW] = w;
							beats[beat][PE*SIMD*WW + slot*SFW +: SFW] = word;
							fill[pe][lane]++;
						end
					end
					if(fill[pe][lane] > group_beats)  group_beats = fill[pe][lane];
				end
			end
			num_beats += group_beats;
			beats[num_beats - 1][WSW-1] = 1;
		end
	endfunction

	// With RS: the input at position pos of the reordered input vector. Lane
	// block b = (pos % SIMD)/RS of input word t = (pos % (SIMD*RWORDS))/SIMD of a
	// window holds the inputs of block RWORDS*b + t, the blocks of a window
	// numbered in the order of the inputs. (A single expression: xsim 2022.2
	// computed a version with local variables wrongly inside the loop of
	// expected(), though right when called on its own.)
	function automatic int source(input int pos);
		if(RS == 0)  return pos;
		return (pos / (SIMD*RWORDS))*SIMD*RWORDS + (RWORDS*((pos % SIMD) / RS) + (pos % (SIMD*RWORDS)) / SIMD)*RS + pos % RS;
	endfunction

	function automatic logic [ACCU_WIDTH-1:0] expected(input int vec, input int row);
		automatic int  acc = 0;
		for(int c = 0; c < MW; c++) begin
			automatic int  x = inputs[vec][source(c)];
			// a bipolar activation is stored as its stream bit: 0 for -1, 1 for +1
			acc += weights[row][c] * (BA? 2*x - 1 : x);
		end
		return ACCU_WIDTH'(acc);
	endfunction

	//- DUT ------------------------------------------------------------------
	logic  rst_n = 0;
	logic [WSW_BA-1:0]  w_tdata = 'x;
	logic  w_tvalid = 0;
	uwire  w_tready;
	logic [ISW_BA-1:0]  in_tdata = 'x;
	logic  in_tvalid = 0;
	uwire  in_tready;
	uwire [OSW_BA-1:0]  out_tdata;
	uwire  out_tvalid;
	logic  out_tready = 0;

	mvu_sfcsr_axi #(
		.MW(MW), .MH(MH), .PE(PE), .SIMD(SIMD),
		.ACTIVATION_WIDTH(AW), .WEIGHT_WIDTH(WW), .ACCU_WIDTH(ACCU_WIDTH),
		.SIGNED_ACTIVATIONS(SA), .BIPOLAR_ACTIVATIONS(BA), .SIGNED_WEIGHTS(SW),
		.REGROUP(RG), .WINDOW(WIN), .WINDOW_BEATS(WINB), .OUT_WORD(OUT_WORD),
		.REORDER_STRIDE(RS), .REORDER_WORDS(RWORDS)
	) dut (
		.ap_clk(clk), .ap_rst_n(rst_n),
		.s_axis_weights_tdata(w_tdata), .s_axis_weights_tvalid(w_tvalid), .s_axis_weights_tready(w_tready),
		.s_axis_input_tdata(in_tdata), .s_axis_input_tvalid(in_tvalid), .s_axis_input_tready(in_tready),
		.m_axis_output_tdata(out_tdata), .m_axis_output_tvalid(out_tvalid), .m_axis_output_tready(out_tready)
	);

	//- Traffic --------------------------------------------------------------
	int  in_words = 0, w_beats = 0, received = 0, errors = 0;
	int  density_in = 0, density_w = 0, density_out = 0;
	int  target = 0;	// input vectors of the current round
	bit  in_accepted = 0, w_accepted = 0;
	bit  running = 0;
	bit  done = 0;

	function automatic logic [ISW_BA-1:0] input_word(input int n);
		automatic logic [ISW_BA-1:0]  word = '0;
		for(int lane = 0; lane < SIMD; lane++)  word[lane*AW +: AW] = inputs[n / SF][(n % SF)*SIMD + lane];
		return word;
	endfunction

	// Monitors sample at the clock edge (values before any update at this edge)
	always @(posedge clk) begin
		in_accepted = rst_n && in_tvalid && in_tready;
		w_accepted  = rst_n && w_tvalid && w_tready;
		if(in_accepted)  in_words++;
		if(w_accepted)   w_beats++;
		if(rst_n && out_tvalid && out_tready) begin
			if(!running || (received >= target*NF)) begin
				errors++;
				if(errors < 5)  $display("%m: spurious output beat (received=%0d)", received);
			end
			else begin
				for(int pe = 0; pe < PE; pe++) begin
					automatic logic [ACCU_WIDTH-1:0]  got = out_tdata[pe*ACCU_WIDTH +: ACCU_WIDTH];
					automatic logic [ACCU_WIDTH-1:0]  ref_val = expected(received / NF, (received % NF)*PE + pe);
					if(got !== ref_val) begin
						errors++;
						if(errors < 5)  $display("%m: vector %0d, row %0d: got %0d, expected %0d", received / NF, (received % NF)*PE + pe, $signed(got), $signed(ref_val));
					end
				end
			end
			received++;
		end
	end

	// Drivers act at the falling edge: hold a pending beat until it is accepted
	always @(negedge clk) begin
		if(!rst_n) begin
			in_tvalid <= 0; in_tdata <= 'x;
			w_tvalid  <= 0; w_tdata  <= 'x;
			out_tready <= 0;
		end
		else begin
			if(!in_tvalid || in_accepted) begin
				if(running && (in_words < target*SF) && (($unsigned($random(seed)) % 100) < density_in)) begin
					in_tvalid <= 1;
					in_tdata  <= input_word(in_words);
				end
				else begin
					in_tvalid <= 0;
					in_tdata  <= 'x;
				end
			end
			// the weights repeat for every input vector, like the output of a memstream
			if(!w_tvalid || w_accepted) begin
				if(running && (($unsigned($random(seed)) % 100) < density_w)) begin
					w_tvalid <= 1;
					w_tdata  <= WSW_BA'(beats[w_beats % num_beats]);
				end
				else begin
					w_tvalid <= 0;
					w_tdata  <= 'x;
				end
			end
			out_tready <= (($unsigned($random(seed)) % 100) < density_out);
		end
	end

	task automatic run_round(input int vectors, input int din, input int dw, input int dout);
		for(int v = 0; v < vectors; v++) begin
			for(int c = 0; c < MW; c++)  inputs[v][c] = SA? rand_range(-(1 << (AW-1)), (1 << (AW-1)) - 1) : rand_range(0, (1 << AW) - 1);
		end
		in_words = 0; w_beats = 0; received = 0;
		target = vectors;
		density_in = din; density_w = dw; density_out = dout;
		running = 1;
		wait(received == vectors*NF);
		// drain: nothing else may come out, and the weights of the last vector are used up
		density_in = 0; density_w = 0; density_out = 100;
		repeat(32) @(posedge clk);
		if(w_beats != vectors*num_beats) begin
			errors++;
			$display("%m: consumed %0d weight beats for %0d vectors of %0d beats each", w_beats, vectors, num_beats);
		end
		running = 0;
		density_out = 0;
		@(posedge clk);
	endtask

	task automatic reset();
		#1 rst_n = 0;
		repeat(3) @(posedge clk);
		#1 rst_n = 1;
		repeat(2) @(posedge clk);
	endtask

	initial begin
		init_weights();
		encode_sfcsr();
		repeat(3) @(posedge clk);
		#1 rst_n = 1;
		repeat(2) @(posedge clk);

		// everything available, choking output: exercises the lock and the queue bound
		run_round(VECTORS, 100, 100, 20);
		// balanced
		run_round(VECTORS, 60, 60, 60);
		// starved for input words
		run_round(VECTORS, 15, 100, 100);
		// starved for weights
		run_round(VECTORS, 100, 15, 100);
		// bursty output ready
		run_round(VECTORS, 90, 90, 5);

		// reset in the middle of traffic, then a fresh round: the weight source
		// restarts from its first beat like a memstream does
		for(int c = 0; c < MW; c++)  inputs[0][c] = 0;
		in_words = 0; w_beats = 0; received = 0; target = 1;
		density_in = 100; density_w = 100; density_out = 0; running = 1;
		repeat(SF/2 + num_beats/2 + 2) @(posedge clk);
		running = 0;
		reset();
		run_round(VECTORS, 80, 80, 50);

		// throughput without back-pressure: the larger of the input words and
		// the weight beats per vector, measured between the first and the last
		// output beat of the final VECTORS-1 vectors
		begin
			automatic int  period = SF > num_beats? SF : num_beats;
			automatic time  t_first, t_last;
			reset();
			for(int v = 0; v < VECTORS; v++) begin
				for(int c = 0; c < MW; c++)  inputs[v][c] = SA? rand_range(-(1 << (AW-1)), (1 << (AW-1)) - 1) : rand_range(0, (1 << AW) - 1);
			end
			in_words = 0; w_beats = 0; received = 0; target = VECTORS;
			density_in = 100; density_w = 100; density_out = 100; running = 1;
			wait(received == NF);
			t_first = $time;
			wait(received == VECTORS*NF);
			t_last = $time;
			if((t_last - t_first) != 10*period*(VECTORS-1)) begin
				errors++;
				$display("%m: %0d vectors took %0d cycles, expected %0d (SF=%0d, beats=%0d)",
					VECTORS-1, (t_last - t_first)/10, period*(VECTORS-1), SF, num_beats);
			end
			repeat(32) @(posedge clk);
			running = 0;
		end

		if(errors == 0)  $display("%m: OK (SF=%0d, NF=%0d, beats=%0d of %0d dense steps)", SF, NF, num_beats, NF*SF);
		else             $display("%m: %0d errors (SF=%0d, NF=%0d, beats=%0d)", errors, SF, NF, num_beats);
		done = 1;
	end

endmodule : tb_instance
