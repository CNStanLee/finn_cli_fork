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
 * @brief	Folded Matrix Vector Unit (MVU) for sparse weights in SF-CSR form.
 * @details
 *	The unit keeps the PE x SIMD multipliers ("slots") of a folded MVU but only
 *	processes the nonzero weights, which arrive on the weight stream in SF-CSR
 *	form (see src/finn/util/sfcsr.py). Each beat of the weight stream holds
 *	for every slot (pe, lane) a weight and the index of the input word whose
 *	element `lane` it is multiplied with, and a flag marking the last beat of
 *	a group of PE rows:
 *
 *	  [ last | idx[PE-1][SIMD-1] ... idx[0][0] | val[PE-1][SIMD-1] ... val[0][0] ]
 *
 *	A padded slot carries a weight of zero.
 *
 *	With BIPOLAR_ACTIVATIONS the single bit of an activation stands for -1
 *	(0) or +1 (1), as on the streams of all other FINN layers.
 *
 *	The SF = MW/SIMD words of an input vector are stored in one small memory
 *	per lane (replicated for every eight slots of the lane, in block RAM
 *	if it is large), which the slots of that lane read at the index of their
 *	weight.
 *	There are two banks of this memory: the next input vector is received
 *	while the current one is being processed, so that the unit takes the
 *	larger of SF and the number of weight beats in cycles per input vector.
 *
 *	The compute pipeline is free-running: memory read, multiplication, an
 *	adder tree over the lanes and the accumulation over the beats of a row
 *	group. Its results are caught in an output queue that absorbs the beats
 *	still in flight when the consumer applies back-pressure, as in
 *	mvu_vvu_axi.sv.
 *
 *	With WINDOW the weights index their input word within a window instead
 *	of among all SF input words: the input words of a vector are cut into
 *	windows of WINDOW words, every row group spends WINDOW_BEATS beats on
 *	each window in turn, and the index of a weight is the place of its input
 *	word in the window of its beat. This takes weights of which no slot has
 *	more than WINDOW_BEATS in a window, as N:M sparsity along the lanes
 *	guarantees, and shortens the index from clog2(SF) to clog2(WINDOW) bits.
 *
 *	With REGROUP a row group computes rows of different output words: row
 *	`pe` of row group `g` belongs to output word OUT_WORD[g][pe], at its
 *	position `pe`. Rows with many nonzero weights can share a row group this
 *	way, which takes fewer beats. The results are then collected in a memory
 *	per position and put out in the order of the output words once all row
 *	groups of an input vector are done. This memory has banks for the
 *	input vectors in flight and takes the place of the output queue.
 *
 *	With REORDER_STRIDE the inputs are reordered before they are stored: every
 *	window of REORDER_WORDS input words is cut into blocks of REORDER_STRIDE
 *	lanes, numbered in the order of the inputs, and lane block b of input
 *	word t of the window gets block REORDER_WORDS*b + t (mvu_sfcsr_reorder).
 *	The weights are stored for the inputs in this order
 *	(finn.util.sfcsr.lane_block_order). Weights pruned to N:M along the lanes
 *	at the stride REORDER_STRIDE with groups of REORDER_WORDS then keep all
 *	slots full at a SIMD that is a multiple of it.
 *****************************************************************************/

module mvu_sfcsr_axi #(
	int unsigned  MW,
	int unsigned  MH,
	int unsigned  PE,
	int unsigned  SIMD,

	int unsigned  ACTIVATION_WIDTH,
	int unsigned  WEIGHT_WIDTH,
	int unsigned  ACCU_WIDTH,
	bit  SIGNED_ACTIVATIONS  = 0,
	bit  BIPOLAR_ACTIVATIONS = 0,	// single-bit activations encoding -1 (0) and +1 (1)
	bit  SIGNED_WEIGHTS      = 1,
	bit  SIGNED_OUTPUT      = 1,	// sign-extend the padding bits of the output beat
	int unsigned  MULT_STYLE = 0,	// 0: left to synthesis, 1: LUTs, 2: DSPs
	bit  REGROUP = 0,	// row groups compute rows of other output words, see OUT_WORD
	int unsigned  PERIOD = 0,	// with REGROUP: cycles per input vector, 0 if not known
	int unsigned  WINDOW = 0,	// input words per window that the weights index within, 0: they index among all input words
	int unsigned  WINDOW_BEATS = 1,	// with WINDOW: beats that every row group spends on a window
	int unsigned  REORDER_STRIDE = 0,	// lanes per block of the input reordering, 0: inputs in their order
	int unsigned  REORDER_WORDS  = 1,	// with REORDER_STRIDE: input words per window of the input reordering

	// Safely deducible parameters
	localparam int unsigned  SF = MW/SIMD,
	localparam int unsigned  NF = MH/PE,
	localparam int unsigned  IDX_RANGE = WINDOW > 0? WINDOW : SF,	// input words that an index selects among
	localparam int unsigned  SFIDX_WIDTH = IDX_RANGE > 1? $clog2(IDX_RANGE) : 1,
	localparam int unsigned  WINDOWS = SF/IDX_RANGE,
	localparam int unsigned  WIN_WIDTH = WINDOWS > 1? $clog2(WINDOWS) : 0,
	localparam int unsigned  OUT_WORD_WIDTH = NF > 1? $clog2(NF) : 1,
	localparam int unsigned  WEIGHT_STREAM_WIDTH    = PE*SIMD*(WEIGHT_WIDTH + SFIDX_WIDTH) + 1,
	localparam int unsigned  WEIGHT_STREAM_WIDTH_BA = (WEIGHT_STREAM_WIDTH + 7)/8 * 8,
	localparam int unsigned  INPUT_STREAM_WIDTH     = SIMD * ACTIVATION_WIDTH,
	localparam int unsigned  INPUT_STREAM_WIDTH_BA  = (INPUT_STREAM_WIDTH  + 7)/8 * 8,
	localparam int unsigned  OUTPUT_STREAM_WIDTH    = PE*ACCU_WIDTH,
	localparam int unsigned  OUTPUT_STREAM_WIDTH_BA = (OUTPUT_STREAM_WIDTH + 7)/8 * 8,

	// With REGROUP: the output word of the row at position pe of row group g
	// in the bits (g*PE + pe)*OUT_WORD_WIDTH +: OUT_WORD_WIDTH
	parameter logic [NF*PE*OUT_WORD_WIDTH-1:0]  OUT_WORD = '0
)(
	// Global Control
	input	logic  ap_clk,
	input	logic  ap_rst_n,

	// Weight Stream: SF-CSR beats
	input	logic [WEIGHT_STREAM_WIDTH_BA-1:0]  s_axis_weights_tdata,
	input	logic  s_axis_weights_tvalid,
	output	logic  s_axis_weights_tready,

	// Input Stream
	input	logic [INPUT_STREAM_WIDTH_BA-1:0]  s_axis_input_tdata,
	input	logic  s_axis_input_tvalid,
	output	logic  s_axis_input_tready,

	// Output Stream
	output	logic [OUTPUT_STREAM_WIDTH_BA-1:0]  m_axis_output_tdata,
	output	logic  m_axis_output_tvalid,
	input	logic  m_axis_output_tready
);

	//- Parameter Sanity Checks ---------------------------------------------
	initial begin
		if(MW % SIMD != 0) begin
			$error("%m: Matrix width (%0d) is not a multiple of SIMD (%0d).", MW, SIMD);
			$finish;
		end
		if(MH % PE != 0) begin
			$error("%m: Matrix height (%0d) is not a multiple of PE (%0d).", MH, PE);
			$finish;
		end
		if(MULT_STYLE > 2) begin
			$error("%m: Unknown MULT_STYLE %0d.", MULT_STYLE);
			$finish;
		end
		if(BIPOLAR_ACTIVATIONS && (ACTIVATION_WIDTH != 1)) begin
			$error("%m: Bipolar activations have a single bit, not %0d.", ACTIVATION_WIDTH);
			$finish;
		end
		if((WINDOW > 0) && ((SF % WINDOW != 0) || (WINDOW_BEATS == 0))) begin
			$error("%m: The %0d input words do not split into windows of %0d, or no beats per window.", SF, WINDOW);
			$finish;
		end
		if((REORDER_STRIDE > 0) && ((SIMD % REORDER_STRIDE != 0) || (REORDER_WORDS == 0) || (SF % REORDER_WORDS != 0))) begin
			$error("%m: %0d lanes do not split into blocks of %0d, or %0d input words not into windows of %0d.", SIMD, REORDER_STRIDE, SF, REORDER_WORDS);
			$finish;
		end
	end

	uwire  clk = ap_clk;
	uwire  rst = !ap_rst_n;

	//- Structured Views of the Streams -------------------------------------
	typedef logic [SIMD-1:0][ACTIVATION_WIDTH-1:0]         act_word_t;
	typedef logic [PE-1:0][SIMD-1:0][WEIGHT_WIDTH-1:0]     val_t;
	typedef logic [PE-1:0][SIMD-1:0][SFIDX_WIDTH-1:0]      idx_t;
	typedef logic [PE-1:0][SIMD-1:0][ACTIVATION_WIDTH-1:0] act_t;
	typedef logic [PE-1:0][ACCU_WIDTH-1:0]                 output_t;

	//	The input words, reordered with REORDER_STRIDE
	uwire act_word_t  iword;
	uwire  ivld;
	uwire  irdy;
	if(REORDER_STRIDE > 0) begin : genInReorder
		mvu_sfcsr_reorder #(
			.SIMD(SIMD), .ACTIVATION_WIDTH(ACTIVATION_WIDTH),
			.STRIDE(REORDER_STRIDE), .WORDS(REORDER_WORDS)
		) reorder (
			.clk, .rst,
			.idat(s_axis_input_tdata[INPUT_STREAM_WIDTH-1:0]), .ivld(s_axis_input_tvalid), .irdy(s_axis_input_tready),
			.odat(iword), .ovld(ivld), .ordy(irdy)
		);
	end : genInReorder
	else begin : genInDirect
		assign	iword = s_axis_input_tdata[INPUT_STREAM_WIDTH-1:0];
		assign	ivld  = s_axis_input_tvalid;
		assign	s_axis_input_tready = irdy;
	end : genInDirect

	uwire val_t  w_val  = s_axis_weights_tdata[0 +: $bits(val_t)];
	uwire idx_t  w_idx  = s_axis_weights_tdata[$bits(val_t) +: $bits(idx_t)];
	uwire        w_last = s_axis_weights_tdata[WEIGHT_STREAM_WIDTH-1];

	//- Bank Management -----------------------------------------------------
	//	A bank is full once it holds all SF words of an input vector and is
	//	released with the last weight beat of the last row group. The write
	//	side only ever fills an empty bank and the read side only ever reads
	//	a full one, so that they never work on the same bank.
	uwire  idle;	// output queue is backing up, or no bank is free for results

	//	An input word is stored at its place in its window, and a weight beat
	//	reads the window that its row group has got to. Without WINDOW the
	//	single window is the whole input vector. The window counters have a
	//	spare bit so that they exist for a single window, too.
	localparam int unsigned  ADDR_WIDTH = 1 + WIN_WIDTH + SFIDX_WIDTH;
	typedef logic [ADDR_WIDTH-1:0]  addr_t;

	logic [1:0]              Full   = '0;
	logic                    WrBank =  0;
	logic [WIN_WIDTH:0]      WrWin  = '0;
	logic [SFIDX_WIDTH-1:0]  WrIdx  = '0;
	logic                    RdBank =  0;
	logic [WIN_WIDTH:0]      RdWin  = '0;
	logic [$clog2(WINDOW_BEATS+1)-1:0]  RdWinBeat = '0;
	logic [$clog2(NF+1)-1:0] RdGrp  = '0;

	assign	irdy = !Full[WrBank];
	uwire  wr      = ivld && irdy;
	uwire  wr_wrap = wr && (WrIdx == IDX_RANGE-1);
	uwire  wr_done = wr_wrap && (WrWin == WINDOWS-1);
	uwire addr_t  wr_addr = (addr_t'(WrBank) << (WIN_WIDTH + SFIDX_WIDTH)) | (addr_t'(WrWin) << SFIDX_WIDTH) | addr_t'(WrIdx);
	uwire addr_t  rd_base = (addr_t'(RdBank) << (WIN_WIDTH + SFIDX_WIDTH)) | (addr_t'(RdWin) << SFIDX_WIDTH);

	assign	s_axis_weights_tready = Full[RdBank] && !idle;
	uwire  rd      = s_axis_weights_tvalid && s_axis_weights_tready;
	uwire  rd_last = rd && w_last;
	uwire  rd_done = rd_last && (RdGrp == NF-1);

	always_ff @(posedge clk) begin
		if(rst) begin
			Full   <= '0;
			WrBank <=  0;
			WrWin  <= '0;
			WrIdx  <= '0;
			RdBank <=  0;
			RdWin  <= '0;
			RdWinBeat <= '0;
			RdGrp  <= '0;
		end
		else begin
			if(wr)       WrIdx <= wr_wrap? '0 : WrIdx + 1;
			if(wr_wrap)  WrWin <= wr_done? '0 : WrWin + 1;
			if(rd && (WINDOW > 0)) begin
				// a row group starts over at the first window
				if(w_last || (RdWinBeat == WINDOW_BEATS-1)) begin
					RdWinBeat <= '0;
					RdWin     <= w_last? '0 : RdWin + 1;
				end
				else  RdWinBeat <= RdWinBeat + 1;
			end
			if(wr_done) begin
				Full[WrBank] <= 1;
				WrBank <= !WrBank;
			end

			if(rd_last)  RdGrp <= rd_done? '0 : RdGrp + 1;
			if(rd_done) begin
				Full[RdBank] <= 0;
				RdBank <= !RdBank;
			end
		end
	end

	//- Stage 1: Activation Memories and Weight Registers --------------------
	//	The memory of a lane holds that lane's element of every input word of
	//	both banks. It is read by the PE slots of the lane, each at the index
	//	of its own weight. Synthesis only maps a memory with a limited number
	//	of ports to RAM and dissolves it into registers and multiplexers
	//	otherwise, so that a lane has one copy of its memory for every
	//	ACT_MEM_SLOTS of its slots. A memory of more bits than half a RAMB18
	//	goes to block RAM, which synthesis replicates for every slot, a
	//	smaller one to distributed RAM.
	localparam int unsigned  ACT_MEM_SLOTS  = 8;
	localparam int unsigned  ACT_MEM_COPIES = (PE + ACT_MEM_SLOTS-1) / ACT_MEM_SLOTS;
	localparam int unsigned  ACT_MEM_DEPTH  = 2**ADDR_WIDTH;
	localparam  ACT_MEM_STYLE = ACT_MEM_DEPTH * ACTIVATION_WIDTH > 9216? "block" : "distributed";
	act_t  A1 = 'x;
	val_t  W1 = 'x;
	always_ff @(posedge clk) begin
		W1 <= w_val;
	end
	for(genvar  lane = 0; lane < SIMD; lane++) begin : genLane
		for(genvar  c = 0; c < ACT_MEM_COPIES; c++) begin : genCopy
			(* ram_style = ACT_MEM_STYLE *)
			logic [ACTIVATION_WIDTH-1:0]  Mem[ACT_MEM_DEPTH];
			always_ff @(posedge clk) begin
				if(wr)  Mem[wr_addr] <= iword[lane];
			end
			for(genvar  pe = c*ACT_MEM_SLOTS; (pe < PE) && (pe < (c+1)*ACT_MEM_SLOTS); pe++) begin : genPE
				always_ff @(posedge clk) begin
					A1[pe][lane] <= Mem[rd_base | addr_t'(w_idx[pe][lane])];
				end
			end : genPE
		end : genCopy
	end : genLane

`ifndef SYNTHESIS
	always_ff @(posedge clk) begin
		if(!rst && rd) begin
			for(int unsigned  pe = 0; pe < PE; pe++) begin
				for(int unsigned  lane = 0; lane < SIMD; lane++) begin
					assert(w_idx[pe][lane] < IDX_RANGE) else begin
						$error("%m: Input word index %0d of slot (%0d, %0d) exceeds its range of %0d.", w_idx[pe][lane], pe, lane, IDX_RANGE);
					end
				end
			end
			if(WINDOW > 0) begin
				assert(w_last == ((RdWin == WINDOWS-1) && (RdWinBeat == WINDOW_BEATS-1))) else begin
					$error("%m: A row group has to take %0d beats for each of its %0d windows.", WINDOW_BEATS, WINDOWS);
				end
			end
		end
	end
`endif

	//- Stage 2: Multiplication ---------------------------------------------
	localparam int unsigned  PROD_WIDTH = ACTIVATION_WIDTH + WEIGHT_WIDTH + 2;
	typedef logic signed [PROD_WIDTH-1:0]  prod_t;
	uwire prod_t  P2[PE][SIMD];
	for(genvar  pe = 0; pe < PE; pe++) begin : genMulPE
		for(genvar  lane = 0; lane < SIMD; lane++) begin : genMulLane
			uwire signed [ACTIVATION_WIDTH:0]  a;
			if(BIPOLAR_ACTIVATIONS) begin : genBipolar
				// 0 -> -1 (2'b11), 1 -> +1 (2'b01)
				assign	a = $signed({ !A1[pe][lane][0], 1'b1 });
			end : genBipolar
			else begin : genInteger
				assign	a = $signed({ SIGNED_ACTIVATIONS && A1[pe][lane][ACTIVATION_WIDTH-1], A1[pe][lane] });
			end : genInteger
			uwire signed [WEIGHT_WIDTH    :0]  w = $signed({ SIGNED_WEIGHTS     && W1[pe][lane][WEIGHT_WIDTH    -1], W1[pe][lane] });
			if(MULT_STYLE == 1) begin : genLut
				(* USE_DSP = "no" *)
				prod_t  P = 'x;
				always_ff @(posedge clk)  P <= a * w;
				assign	P2[pe][lane] = P;
			end : genLut
			else if(MULT_STYLE == 2) begin : genDsp
				(* USE_DSP = "yes" *)
				prod_t  P = 'x;
				always_ff @(posedge clk)  P <= a * w;
				assign	P2[pe][lane] = P;
			end : genDsp
			else begin : genAuto
				prod_t  P = 'x;
				always_ff @(posedge clk)  P <= a * w;
				assign	P2[pe][lane] = P;
			end : genAuto
		end : genMulLane
	end : genMulPE

	//- Stages 3 to 2+TREE_LEVELS: Adder Tree over the Lanes ----------------
	localparam int unsigned  TREE_LEVELS = $clog2(SIMD);
	localparam int unsigned  SUM_WIDTH   = PROD_WIDTH + TREE_LEVELS;
	typedef logic signed [SUM_WIDTH-1:0]  sum_t;
	uwire sum_t  row_sum[PE];
	for(genvar  pe = 0; pe < PE; pe++) begin : genTreePE
		// Level l holds ceil(SIMD / 2^l) partial sums
		uwire sum_t  node[TREE_LEVELS+1][SIMD];
		for(genvar  l = 0; l <= TREE_LEVELS; l++) begin : genLevel
			localparam int unsigned  N = (SIMD + (1 << l) - 1) >> l;
			for(genvar  i = 0; i < N; i++) begin : genNode
				if(l == 0) begin : genLeaf
					assign	node[0][i] = P2[pe][i];
				end : genLeaf
				else begin : genSum
					localparam int unsigned  N_PREV = (SIMD + (1 << (l-1)) - 1) >> (l-1);
					sum_t  S = 'x;
					if(2*i+1 < N_PREV) begin : genAdd
						always_ff @(posedge clk)  S <= node[l-1][2*i] + node[l-1][2*i+1];
					end : genAdd
					else begin : genPass
						always_ff @(posedge clk)  S <= node[l-1][2*i];
					end : genPass
					assign	node[l][i] = S;
				end : genSum
			end : genNode
		end : genLevel
		assign	row_sum[pe] = node[TREE_LEVELS][0];
	end : genTreePE

	//- Valid and Last Flags alongside the Pipeline --------------------------
	//	Position 0 belongs to stage 1, the top position to the row sums.
	localparam int unsigned  SUM_STAGE = 2 + TREE_LEVELS;
	logic [SUM_STAGE-1:0]  VldPipe  = '0;
	logic [SUM_STAGE-1:0]  LastPipe = '0;
	always_ff @(posedge clk) begin
		if(rst) begin
			VldPipe  <= '0;
			LastPipe <= '0;
		end
		else begin
			VldPipe  <= { VldPipe [SUM_STAGE-2:0], rd };
			LastPipe <= { LastPipe[SUM_STAGE-2:0], rd_last };
		end
	end
	uwire  sum_vld  = VldPipe [SUM_STAGE-1];
	uwire  sum_last = LastPipe[SUM_STAGE-1];

	//- Final Stage: Accumulation over the Beats of a Row Group -------------
	logic     First = 1;	// next beat starts a new row group
	output_t  Acc   = 'x;
	logic     OVld0 = 0;
	output_t  ODat0 = 'x;
	uwire output_t  acc_next;
	for(genvar  pe = 0; pe < PE; pe++) begin : genAccPE
		uwire signed [ACCU_WIDTH-1:0]  addend = ACCU_WIDTH'(row_sum[pe]);
		assign	acc_next[pe] = (First? '0 : Acc[pe]) + addend;
	end : genAccPE
	always_ff @(posedge clk) begin
		if(rst) begin
			First <= 1;
			Acc   <= 'x;
			OVld0 <= 0;
			ODat0 <= 'x;
		end
		else begin
			if(sum_vld) begin
				First <= sum_last;
				Acc   <= acc_next;
			end
			OVld0 <= sum_vld && sum_last;
			ODat0 <= acc_next;
		end
	end
	uwire  ovld = OVld0;
	uwire output_t  odat = ODat0;

	//- Output ---------------------------------------------------------------
	localparam int unsigned  CORE_LATENCY  = SUM_STAGE + 1;
	uwire           out_vld;
	uwire output_t  out_dat;
	if(!REGROUP) begin : blkOutput
		//- Output Queue (as in mvu_vvu_axi.sv blkOutput) --------------------
		//	Every beat in the pipeline may complete a row group, so that up to
		//	CORE_LATENCY results can still arrive after the lock has engaged,
		//	on top of the one that is queued when it does.
		localparam int unsigned  MAX_IN_FLIGHT = CORE_LATENCY + 2;
		logic signed [$clog2(MAX_IN_FLIGHT+1):0]  OPtr = '1;	// -1 | 0, 1, ..., MAX_IN_FLIGHT
		(* SHREG_EXTRACT = "YES" *)
		output_t  OBuf[0:MAX_IN_FLIGHT];
		logic     OVld  =  0;
		output_t  OReg  = 'x;
		logic     OLock =  0;	// Lock upon backpressure (second entry into queue)

		// Catch every output into (SRL) Output Queue
		always_ff @(posedge clk) begin
			if(ovld)  OBuf <= { odat, OBuf[0:MAX_IN_FLIGHT-1] };
		end

		always_ff @(posedge clk) begin
			if(rst) begin
				OPtr  <= '1;
				OVld  <=  0;
				OReg  <= 'x;
				OLock <=  0;
			end
			else begin
				automatic logic  push = ovld;
				automatic logic  pop  = (m_axis_output_tready || !OVld) && !OPtr[$left(OPtr)];
				assert(pop || !push || (OPtr < $signed(MAX_IN_FLIGHT))) else begin
					$error("%m: Overflowing output queue.");
				end
				OPtr <= OPtr + $signed(push == pop? 0 : push? 1 : -1);

				if(OPtr[$left(OPtr)])                   OLock <= 0;
				else if(OVld && !m_axis_output_tready)  OLock <= 1;

				if(m_axis_output_tready || !OVld) begin
					OVld <= !OPtr[$left(OPtr)];
					OReg <= OBuf[OPtr[$left(OPtr)-1:0]];
				end
			end
		end
		assign	idle = OLock;
		assign	out_vld = OVld;
		assign	out_dat = OReg;

	end : blkOutput
	else begin : blkReorder
		//- Output Reordering ------------------------------------------------
		//	The results of a row group belong to different output words. Every
		//	position has a memory for its results of an input vector, written
		//	at the output word of the row and read word by word once all row
		//	groups are done. The memory has several banks: the results of the
		//	next input vectors are collected while those of the current one
		//	are put out. Weights are only read while a bank is free for the
		//	results of their input vector, i.e. while fewer input vectors than
		//	banks are between their last weight beat and their last output
		//	word. This takes NF cycles on top of the latency of the pipeline,
		//	during which a vector is completed every PERIOD cycles, at most
		//	every max(SF, NF) cycles: with one bank more than vectors that
		//	complete in that time, the unit never waits for a bank unless the
		//	output stalls. A PERIOD that the weights do not keep costs
		//	throughput, but no results.
		localparam int unsigned  MIN_PERIOD = PERIOD > 0? PERIOD : SF > NF? SF : NF;
		localparam int unsigned  OUT_BANKS_MIN = 1 + (CORE_LATENCY + NF + 2 + MIN_PERIOD-1) / MIN_PERIOD;
		localparam int unsigned  BANK_WIDTH = $clog2(OUT_BANKS_MIN);
		localparam int unsigned  OUT_BANKS  = 2**BANK_WIDTH;
		localparam int unsigned  OUT_MEM_DEPTH = OUT_BANKS * 2**OUT_WORD_WIDTH;
		localparam  OUT_MEM_STYLE = OUT_MEM_DEPTH * ACCU_WIDTH > 9216? "block" : "distributed";

		logic [OUT_BANKS-1:0]       OFull   = '0;	// bank holds the results of an input vector
		logic [BANK_WIDTH-1:0]      OWrBank = '0;
		logic [OUT_WORD_WIDTH-1:0]  OWrGrp  = '0;	// row group of the next result
		logic [BANK_WIDTH-1:0]      ORdBank = '0;
		logic [OUT_WORD_WIDTH-1:0]  ORdIdx  = '0;	// next output word
		logic [BANK_WIDTH:0]        Pend    = '0;	// input vectors that occupy a bank: 0, ..., OUT_BANKS
		logic                       OVld    =  0;

		uwire  wr_last   = ovld && (OWrGrp == NF-1);
		uwire  take      = OFull[ORdBank] && (m_axis_output_tready || !OVld);
		uwire  take_last = take && (ORdIdx == NF-1);
		uwire output_t  rd_dat;
		for(genvar  pe = 0; pe < PE; pe++) begin : genOutPE
			// output word of this position for every row group
			logic [OUT_WORD_WIDTH-1:0]  Rom[NF];
			initial begin
				for(int unsigned  g = 0; g < NF; g++)  Rom[g] = OUT_WORD[(g*PE + pe)*OUT_WORD_WIDTH +: OUT_WORD_WIDTH];
			end

			(* ram_style = OUT_MEM_STYLE *)
			logic [ACCU_WIDTH-1:0]  Mem[OUT_MEM_DEPTH];
			logic [ACCU_WIDTH-1:0]  RdReg = 'x;
			always_ff @(posedge clk) begin
				if(ovld)  Mem[{OWrBank, Rom[OWrGrp]}] <= odat[pe];
				if(take)  RdReg <= Mem[{ORdBank, ORdIdx}];
			end
			assign	rd_dat[pe] = RdReg;
		end : genOutPE

		always_ff @(posedge clk) begin
			if(rst) begin
				OFull   <= '0;
				OWrBank <= '0;
				OWrGrp  <= '0;
				ORdBank <= '0;
				ORdIdx  <= '0;
				Pend    <= '0;
				OVld    <=  0;
			end
			else begin
				assert(!ovld || !OFull[OWrBank]) else begin
					$error("%m: Result for a bank that has not been put out yet.");
				end
				if(ovld)  OWrGrp <= wr_last? '0 : OWrGrp + 1;
				if(wr_last) begin
					OFull[OWrBank] <= 1;
					OWrBank <= OWrBank + 1;
				end

				if(m_axis_output_tready || !OVld)  OVld <= take;
				if(take)  ORdIdx <= take_last? '0 : ORdIdx + 1;
				if(take_last) begin
					OFull[ORdBank] <= 0;
					ORdBank <= ORdBank + 1;
				end

				Pend <= Pend + (rd_done && !take_last) - (take_last && !rd_done);
			end
		end
		assign	idle = Pend[BANK_WIDTH];
		assign	out_vld = OVld;
		assign	out_dat = rd_dat;

	end : blkReorder

	assign	m_axis_output_tvalid = out_vld;
	if(OUTPUT_STREAM_WIDTH_BA > OUTPUT_STREAM_WIDTH) begin : genPad
		assign	m_axis_output_tdata = {
			{(OUTPUT_STREAM_WIDTH_BA-OUTPUT_STREAM_WIDTH){SIGNED_OUTPUT? out_dat[PE-1][ACCU_WIDTH-1] : 1'b0}},
			out_dat
		};
	end : genPad
	else begin : genNoPad
		assign	m_axis_output_tdata = out_dat;
	end : genNoPad

endmodule : mvu_sfcsr_axi


/**
 * Reorders every window of WORDS input words by blocks of STRIDE lanes: the
 * blocks of a window are numbered in the order of the inputs, block n being
 * lane block n % (SIMD/STRIDE) of input word n / (SIMD/STRIDE), and lane block
 * b of input word t of the window gets block WORDS*b + t. It takes an input
 * word and puts out one in every cycle, WORDS+1 cycles later.
 */
module mvu_sfcsr_reorder #(
	int unsigned  SIMD,
	int unsigned  ACTIVATION_WIDTH,
	int unsigned  STRIDE,	// lanes per block
	int unsigned  WORDS	// input words per window
)(
	input	logic  clk,
	input	logic  rst,

	input	logic [SIMD*ACTIVATION_WIDTH-1:0]  idat,
	input	logic  ivld,
	output	logic  irdy,

	output	logic [SIMD*ACTIVATION_WIDTH-1:0]  odat,
	output	logic  ovld,
	input	logic  ordy
);
	localparam int unsigned  BLOCKS = SIMD/STRIDE;	// lane blocks per input word
	localparam int unsigned  BLOCK_BITS = STRIDE*ACTIVATION_WIDTH;
	localparam int unsigned  WORD_BITS  = SIMD*ACTIVATION_WIDTH;

	initial begin
		if((STRIDE == 0) || (SIMD % STRIDE != 0) || (WORDS == 0)) begin
			$error("%m: %0d lanes do not split into blocks of %0d, or no input words per window.", SIMD, STRIDE);
			$finish;
		end
	end

	//	A window is collected in In, In[0] being its first input word, while
	//	the previous one leaves from Out, Out[0] first. Once In is complete
	//	and Out is about to be empty, the reordered window moves to Out.
	typedef logic [WORD_BITS-1:0]  word_t;
	word_t  In [WORDS];
	word_t  Out[WORDS];
	logic [$clog2(WORDS+1)-1:0]  InCnt  = '0;	// input words collected
	logic [$clog2(WORDS+1)-1:0]  OutCnt = '0;	// input words still to put out

	uwire  full = InCnt == WORDS;
	uwire  take = full && ((OutCnt == 0) || ((OutCnt == 1) && ordy));
	assign	irdy = !full || take;
	assign	ovld = OutCnt != 0;
	assign	odat = Out[0];

	always_ff @(posedge clk) begin
		if(rst) begin
			InCnt  <= '0;
			OutCnt <= '0;
		end
		else begin
			InCnt <= (take? '0 : InCnt) + (ivld && irdy);
			if(take)               OutCnt <= WORDS;
			else if(ovld && ordy)  OutCnt <= OutCnt - 1;
		end
	end

	always_ff @(posedge clk) begin
		if(ivld && irdy) begin
			for(int unsigned  u = 0; u < WORDS-1; u++)  In[u] <= In[u+1];
			In[WORDS-1] <= idat;
		end
		if(take) begin
			for(int unsigned  t = 0; t < WORDS; t++) begin
				for(int unsigned  b = 0; b < BLOCKS; b++) begin
					Out[t][b*BLOCK_BITS +: BLOCK_BITS] <= In[(WORDS*b + t) / BLOCKS][((WORDS*b + t) % BLOCKS)*BLOCK_BITS +: BLOCK_BITS];
				end
			end
		end
		else if(ovld && ordy) begin
			for(int unsigned  t = 0; t < WORDS-1; t++)  Out[t] <= Out[t+1];
		end
	end

endmodule : mvu_sfcsr_reorder
