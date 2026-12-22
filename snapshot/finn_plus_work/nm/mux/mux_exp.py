# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Place of the choice in an N:M unit (2026-12-21): the same single layers as nm/x1a, once in the sparse core of FlowSparse (group in time, private
ports) and once in the multiplexer engine rtl/mvu_nmmux_axi.sv (group in space, shared port), both behind the same weight memory (memstream_axi).
usage: mux_exp.py gen <dir> <time|space> MW MH WBITS N M LANES PE [reorder]
       LANES: inputs per word. time: multipliers per PE = LANES, N beats per window of M words; space: multipliers per PE = LANES*N/M.
       reorder S (time only): the mask was trained at stride S < LANES, the unit reorders its inputs by blocks of S (S = 1: conventional mask)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/mnt/data6/finn_plus_work/nm")
from nm_masks import masks, quantize
R = "/mnt/data6/finn_plus_work/worktrees/x50/finn-rtllib"
SRC = [f"{R}/axi/hdl/axilite.sv", f"{R}/memstream/hdl/memstream.sv", f"{R}/memstream/hdl/memstream_axi.sv", f"{R}/mvu_sfcsr/mvu_sfcsr_axi.sv", "/mnt/data6/finn_plus_work/nm/mux/rtl/mvu_nmmux_axi.sv"]


def words_time(w, lanes, pe, n, m, wb):
    """SF-CSR beats of lane N:M weights with windows of m words, n beats each. w: (MW, MH)"""
    mw, mh = w.shape; sf = mw // lanes; ib = max(1, (m - 1).bit_length()); out = []
    for g in range(mh // pe):
        beats = sf // m * n
        for b in range(beats):
            win, k = divmod(b, n); val = idx = 0
            for p in range(pe):
                for l in range(lanes):
                    col = w[np.arange(win * m, (win + 1) * m) * lanes + l, g * pe + p]; nz = np.flatnonzero(col)
                    if k < len(nz): v, i = int(col[nz[k]]), int(nz[k])
                    else: v, i = 0, 0
                    s = p * lanes + l; val |= (v & (2**wb - 1)) << (s * wb); idx |= i << (s * ib)
            last = int(b == beats - 1); t = pe * lanes; out.append(val | idx << (t * wb) | last << (t * (wb + ib)))
    return out, pe * lanes * (wb + ib) + 1


def words_space(w, lanes, pe, n, m, wb):
    """Beats of conventional N:M weights: one input word per beat."""
    mw, mh = w.shape; sf = mw // lanes; ib = (m - 1).bit_length(); K = lanes // m * n; out = []
    for g in range(mh // pe):
        for b in range(sf):
            val = idx = 0
            for p in range(pe):
                for q in range(lanes // m):
                    col = w[b * lanes + q * m:b * lanes + (q + 1) * m, g * pe + p]; nz = np.flatnonzero(col); assert len(nz) <= n
                    for k in range(n):
                        v, i = (int(col[nz[k]]), int(nz[k])) if k < len(nz) else (0, 0)
                        s = p * K + q * n + k; val |= (v & (2**wb - 1)) << (s * wb); idx |= i << (s * ib)
            t = pe * K; out.append(val | idx << (t * wb) | int(b == sf - 1) << (t * (wb + ib)))
    return out, pe * K * (wb + ib) + 1


def gen(d, eng, mw, mh, wb, n, m, lanes, pe, reorder=0, nvec=6):
    os.makedirs(d, exist_ok=True); ab = wb
    stride = lanes if eng == "time" else 1
    g, M_ = masks(mw, mh, n, m, stride if eng == "time" else max(s for s in range(1, 36 // wb + 1) if mw % s == 0)); w = quantize(g, M_["lane" if eng == "time" else "adj"], wb).astype(int)
    wd, width = (words_time if eng == "time" else words_space)(w, lanes, pe, n, m, wb); depth = len(wd)
    pos = np.where(w > 0, w, 0).sum(0) * (2**ab - 1); neg = np.where(w < 0, w, 0).sum(0) * (2**ab - 1); acc = max(int(pos.max()).bit_length() + 1, int(-neg.min() - 1).bit_length() + 1 if neg.min() < 0 else 1)
    open(f"{d}/weights.dat", "w").write("\n".join(f"{x:0{(width + 3) // 4}x}" for x in wd) + "\n")
    wba, iba, oba = (width + 7) // 8 * 8, (lanes * ab + 7) // 8 * 8, (pe * acc + 7) // 8 * 8
    core = (f"mvu_sfcsr_axi #(.MW({mw}), .MH({mh}), .PE({pe}), .SIMD({lanes}), .ACTIVATION_WIDTH({ab}), .WEIGHT_WIDTH({wb}), .ACCU_WIDTH({acc}), .MULT_STYLE(1), .WINDOW({m}), .WINDOW_BEATS({n}), .REORDER_STRIDE({reorder}), .REORDER_WORDS({m if reorder else 1}))"
            if eng == "time" else f"mvu_nmmux_axi #(.MW({mw}), .MH({mh}), .PE({pe}), .LANES({lanes}), .N({n}), .M({m}), .ACTIVATION_WIDTH({ab}), .WEIGHT_WIDTH({wb}), .ACCU_WIDTH({acc}), .MULT_STYLE(1))")
    aw = int(np.ceil(np.log2(depth * 2**int(np.ceil(np.log2((width + 31) // 32)))))) + 2
    cfgp = (f",\n	output logic awready, input logic awvalid, input logic [2:0] awprot, input logic [{aw-1}:0] awaddr, output logic wready, input logic wvalid, input logic [31:0] wdata, input logic [3:0] wstrb, input logic bready, output logic bvalid, output logic [1:0] bresp,"
            f"\n	output logic arready, input logic arvalid, input logic [2:0] arprot, input logic [{aw-1}:0] araddr, input logic rready, output logic rvalid, output logic [1:0] rresp, output logic [31:0] rdata")
    cfgc = ".awready, .awvalid, .awprot, .awaddr, .wready, .wvalid, .wdata, .wstrb, .bready, .bvalid, .bresp, .arready, .arvalid, .arprot, .araddr, .rready, .rvalid, .rresp, .rdata,"
    ram = "distributed" if depth <= 64 and os.environ.get("RAM", "auto") == "shallow" else "auto"
    open(f"{d}/top.sv", "w").write(f'''module top(input logic ap_clk, input logic ap_rst_n, input logic [{iba-1}:0] in0_V_TDATA, input logic in0_V_TVALID, output logic in0_V_TREADY,
	output logic [{oba-1}:0] out0_V_TDATA, output logic out0_V_TVALID, input logic out0_V_TREADY{cfgp});
	uwire [{wba-1}:0] wdat; uwire wvld, wrdy;
	memstream_axi #(.SETS(1), .DEPTH({depth}), .WIDTH({width}), .INIT_FILE("{d}/weights.dat"), .RAM_STYLE("{ram}")) wstrm (
		.clk(ap_clk), .clk2x(1'b0), .rst(!ap_rst_n), {cfgc} .s_axis_0_tready(), .s_axis_0_tvalid(1'b0), .s_axis_0_tdata('0),
		.m_axis_0_tready(wrdy), .m_axis_0_tvalid(wvld), .m_axis_0_tdata(wdat));
	{core} core (.ap_clk, .ap_rst_n, .s_axis_weights_tdata(wdat), .s_axis_weights_tvalid(wvld), .s_axis_weights_tready(wrdy),
		.s_axis_input_tdata(in0_V_TDATA), .s_axis_input_tvalid(in0_V_TVALID), .s_axis_input_tready(in0_V_TREADY), .m_axis_output_tdata(out0_V_TDATA), .m_axis_output_tvalid(out0_V_TVALID), .m_axis_output_tready(out0_V_TREADY));
endmodule
''')
    rng = np.random.default_rng(1); X = rng.integers(0, 2**ab, (nvec, mw)); Y = X @ w
    if reorder:  # block M*b + t of a window (in the order of arrival) becomes lane block b of word t
        S, K_ = reorder, lanes // reorder; Z = np.empty_like(X)
        for q in range(mw // (m * lanes)):
            for b in range(K_):
                for t in range(m): Z[:, q * m * lanes + (m * b + t) * S:][:, :S] = X[:, (q * m + t) * lanes + b * S:][:, :S]
        X = Z
    iw = [sum(int(X[v, s * lanes + l]) << (l * ab) for l in range(lanes)) for v in range(nvec) for s in range(mw // lanes)]
    ow = [sum((int(Y[v, g * pe + p]) & (2**acc - 1)) << (p * acc) for p in range(pe)) for v in range(nvec) for g in range(mh // pe)]
    open(f"{d}/in.mem", "w").write("\n".join(f"{x:x}" for x in iw) + "\n"); open(f"{d}/exp.mem", "w").write("\n".join(f"{x:x}" for x in ow) + "\n")
    open(f"{d}/tb.sv", "w").write(f'''module tb; logic clk = 0, rst_n = 0; always #2.5 clk = !clk; logic [{iba-1}:0] I[{len(iw)}]; logic [{pe*acc-1}:0] E[{len(ow)}]; initial begin $readmemh("{d}/in.mem", I); $readmemh("{d}/exp.mem", E); repeat(20) @(posedge clk); rst_n <= 1; end
	int ip = 0, op = 0, bad = 0, cyc = 0, first = 0; logic iv = 0; uwire ir, ov; logic orr = 0; uwire [{oba-1}:0] od;
	top dut(.ap_clk(clk), .ap_rst_n(rst_n), .in0_V_TDATA(I[ip < {len(iw)}? ip : 0]), .in0_V_TVALID(rst_n && ip < {len(iw)}), .in0_V_TREADY(ir), .out0_V_TDATA(od), .out0_V_TVALID(ov), .out0_V_TREADY(orr), .awvalid(1'b0), .awprot('0), .awaddr('0), .wvalid(1'b0), .wdata('0), .wstrb('0), .bready(1'b0), .arvalid(1'b0), .arprot('0), .araddr('0), .rready(1'b0), .awready(), .wready(), .bvalid(), .bresp(), .arready(), .rvalid(), .rresp(), .rdata());
	always @(posedge clk) if(rst_n) begin cyc <= cyc + 1; orr <= (op < {len(ow)//2})? 1 : $urandom_range(3) != 0; if(ir && ip < {len(iw)}) ip <= ip + 1;
		if(ov && orr) begin if(od[{pe*acc-1}:0] !== E[op]) begin bad++; if(bad < 4) $display("beat %0d: %h expected %h", op, od[{pe*acc-1}:0], E[op]); end op <= op + 1; if(op == {mh//pe-1}) first = cyc; if(op == {2*(mh//pe)-1}) $display("interval %0d", cyc - first);
			if(op == {len(ow)-1}) begin $display("TB %s: %0d output words, %0d wrong", bad? "FAIL" : "PASS", op + 1, bad); $finish; end end
		if(cyc > 200000) begin $display("TB FAIL: timeout at %0d of {len(ow)}", op); $finish; end end
endmodule
''')
    json.dump(dict(eng=eng, reorder=reorder, mw=mw, mh=mh, wb=wb, n=n, m=m, lanes=lanes, pe=pe, slots=(wba and (lanes if eng == "time" else lanes // m * n) * pe), depth=depth, width=width, acc=acc, cycles=max(depth, mw // lanes), ram=ram), open(f"{d}/config.json", "w"))
    open(f"{d}/files.txt", "w").write("\n".join(SRC + [f"{d}/top.sv"]) + "\n")
    print(d, "cycles", max(depth, mw // lanes), "slots", (lanes if eng == "time" else lanes // m * n) * pe, "word", width, "accu", acc)


if __name__ == "__main__":
    a = sys.argv; gen(os.path.abspath(a[2]), a[3], *map(int, a[4:]))
