"""Generate one configuration of the N:M prototype: weights, synthesis top, testbench, stimuli.

usage: gen.py <dir> MW MH PE SIMD N M WBITS [--ram auto|block|distributed] [--seed S]
N = M gives the dense unit. Weights are Gaussian, pruned to at most N of every M consecutive
inputs of a row by magnitude, and quantized to WBITS; activations are unsigned WBITS wide.
"""
import sys
import json
import numpy as np
from pathlib import Path

RTL = Path(__file__).resolve().parent / "rtl" / "mvu_nm.sv"


def nm_weights(mw, mh, n, m, wbits, seed=0):
    """Weights (MH rows, MW inputs) with at most N nonzeros in every M consecutive inputs."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((mh, mw))
    mag = np.abs(g).reshape(mh, mw // m, m)
    order = np.argsort(-mag, axis=2)
    mask = np.zeros_like(mag, dtype=bool)
    np.put_along_axis(mask, order[:, :, :n], True, axis=2)
    mask = mask.reshape(mh, mw)
    qmax = 2 ** (wbits - 1) - 1
    q = np.round(g / np.abs(g).max() * qmax)
    q = np.where(q == 0, np.sign(g), q)
    return (q * mask).astype(np.int64)


def memory_words(w, pe, simd, n, m, wbits):
    """The weight memory: one integer per step (nf, sf), and the bits of a word."""
    mh, mw = w.shape
    sf, nf, groups = mw // simd, mh // pe, simd // m
    choices = m - n + 1
    sel = (choices - 1).bit_length() if choices > 1 else 0
    entry = wbits + sel
    words = []
    for f in range(nf):
        for s in range(sf):
            word = 0
            for p in range(pe):
                row = w[f * pe + p]
                for g in range(groups):
                    base = s * simd + g * m
                    group = row[base : base + m]
                    used = [int(i) for i in np.flatnonzero(group)]
                    assert len(used) <= n
                    # fill up with the first unused inputs: N inputs in ascending order
                    free = [i for i in range(m) if i not in used]
                    picked = sorted(used + free[: n - len(used)])
                    for k, pos in enumerate(picked):
                        offset = pos - k
                        assert 0 <= offset < choices
                        value = int(group[pos]) & (2**wbits - 1)
                        idx = (p * groups + g) * n + k
                        word |= ((offset << wbits) | value) << (idx * entry)
            words.append(word)
    return words, pe * groups * n * entry


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0])
    mw, mh, pe, simd, n, m, wbits = (int(a) for a in args[1:8])
    ram = sys.argv[sys.argv.index("--ram") + 1] if "--ram" in sys.argv else "auto"
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    abits = wbits
    out.mkdir(parents=True, exist_ok=True)
    w = nm_weights(mw, mh, n, m, wbits, seed)
    sf, nf = mw // simd, mh // pe
    # accumulator: wide enough for every row with all activations at their maximum
    amax = 2**abits - 1
    bound = int(max((np.where(w > 0, w, 0).sum(axis=1) * amax).max(), (-np.where(w < 0, w, 0).sum(axis=1) * amax).max()))
    accu = bound.bit_length() + 1
    words, width = memory_words(w, pe, simd, n, m, wbits)
    digits = -(-width // 4)
    (out / "weights.dat").write_text("\n".join(f"{x:0{digits}x}" for x in words) + "\n")

    # stimuli and expected results
    rng = np.random.default_rng(seed + 1)
    vectors = 6
    x = rng.integers(0, amax + 1, size=(vectors, mw))
    y = x @ w.T
    in_lines, out_lines = [], []
    for v in range(vectors):
        for s in range(sf):
            word = 0
            for i in range(simd):
                word |= int(x[v, s * simd + i]) << (i * abits)
            in_lines.append(f"{word:0{-(-simd * abits // 4)}x}")
        for f in range(nf):
            word = 0
            for p in range(pe):
                word |= (int(y[v, f * pe + p]) & (2**accu - 1)) << (p * accu)
            out_lines.append(f"{word:0{-(-pe * accu // 4)}x}")
    (out / "inputs.dat").write_text("\n".join(in_lines) + "\n")
    (out / "expected.dat").write_text("\n".join(out_lines) + "\n")

    params = dict(MW=mw, MH=mh, PE=pe, SIMD=simd, N=n, M=m, WEIGHT_WIDTH=wbits,
                  ACTIVATION_WIDTH=abits, ACCU_WIDTH=accu)
    plist = ",\n\t\t".join(f".{k}({v})" for k, v in params.items())
    weight_file = (out / "weights.dat").resolve()
    (out / "top.sv").write_text(f"""module top(
	input	logic  clk,
	input	logic  rst,
	output	logic  s_axis_tready,
	input	logic  s_axis_tvalid,
	input	logic [{simd * abits - 1}:0]  s_axis_tdata,
	input	logic  m_axis_tready,
	output	logic  m_axis_tvalid,
	output	logic [{pe * accu - 1}:0]  m_axis_tdata
);
	mvu_nm #(
		{plist},
		.WEIGHT_FILE("{weight_file}"),
		.RAM_STYLE("{ram}")
	) dut (.*);
endmodule : top
""")
    (out / "tb.sv").write_text(f"""`timescale 1ns/1ps
module tb;
	localparam int unsigned  IN_WORDS = {vectors * sf};
	localparam int unsigned  OUT_WORDS = {vectors * nf};
	logic  clk = 0;
	always #2.5ns  clk = !clk;
	logic  rst = 1;
	uwire  s_axis_tready;
	logic  s_axis_tvalid = 0;
	logic [{simd * abits - 1}:0]  s_axis_tdata = 'x;
	logic  m_axis_tready = 0;
	uwire  m_axis_tvalid;
	uwire [{pe * accu - 1}:0]  m_axis_tdata;
	top dut(.*);

	logic [{simd * abits - 1}:0]  Inputs[IN_WORDS];
	logic [{pe * accu - 1}:0]  Expected[OUT_WORDS];
	initial begin
		$readmemh("{(out / 'inputs.dat').resolve()}", Inputs);
		$readmemh("{(out / 'expected.dat').resolve()}", Expected);
	end

	int unsigned  Fed = 0;
	int unsigned  Got = 0;
	int unsigned  Errors = 0;
	int unsigned  Cycles = 0;
	// free running valid and ready, both randomly withheld in the second half
	always @(posedge clk) begin
		if(rst) begin
			s_axis_tvalid <= 0;
			m_axis_tready <= 0;
		end
		else begin
			automatic logic  throttle = Fed >= IN_WORDS/2;
			Cycles <= Cycles + 1;
			if(s_axis_tvalid && s_axis_tready)  Fed <= Fed + 1;
			begin
				automatic int unsigned  nxt = Fed + (s_axis_tvalid && s_axis_tready);
				if(nxt < IN_WORDS && (!throttle || ($urandom()%4 != 0))) begin
					s_axis_tvalid <= 1;
					s_axis_tdata <= Inputs[nxt];
				end
				else begin
					s_axis_tvalid <= 0;
					s_axis_tdata <= 'x;
				end
			end
			m_axis_tready <= !throttle || ($urandom()%3 != 0);
			if(m_axis_tvalid && m_axis_tready) begin
				if(Got >= OUT_WORDS || m_axis_tdata !== Expected[Got]) begin
					Errors <= Errors + 1;
					if(Errors < 5)  $display("MISMATCH word %0d: got %0x expected %0x", Got, m_axis_tdata, Expected[Got]);
				end
				Got <= Got + 1;
			end
		end
	end
	initial begin
		repeat(8) @(posedge clk);
		rst <= 0;
		fork
			begin
				wait(Got == OUT_WORDS);
				repeat(20) @(posedge clk);
			end
			begin
				repeat({20 * vectors * sf * nf + 2000}) @(posedge clk);
				$display("TIMEOUT");
			end
		join_any
		if(Errors == 0 && Got == OUT_WORDS)  $display("TB PASS: %0d output words in %0d cycles", Got, Cycles);
		else  $display("TB FAIL: %0d errors, %0d of %0d output words", Errors, Got, OUT_WORDS);
		$finish;
	end
endmodule : tb
""")
    info = dict(params, SF=sf, NF=nf, ram=ram, word_width=width, depth=sf * nf,
                nonzeros=int(np.count_nonzero(w)), sparsity=float((w == 0).mean()),
                rtl=str(RTL), cycles_per_vector=sf * nf)
    (out / "config.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
