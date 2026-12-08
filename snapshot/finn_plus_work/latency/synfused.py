"""Whole MLP as plain behavioural Verilog with the weights as constants, one register after
every matrix product and every activation, behind the same stream wrapper as fused.py: the
constant propagation and the adder trees are left to the synthesiser.

usage: synfused.py MODEL_int.onnx OUTDIR
"""
import sys
import json
from pathlib import Path
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper

model = ModelWrapper(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
idt = model.get_tensor_datatype(model.graph.input[0].name)
bipolar = idt.get_canonical_name() == "BIPOLAR"
layers = []
for node in model.graph.node:
    p = model.get_initializer(node.input[1]).astype(np.float64)
    layers.append(("matmul", p) if node.op_type == "MatMul" else ("thresh", np.ceil(p)))
mw = layers[0][1].shape[0]

lines = []
# current vector: list of (expression as signed, lo, hi)
if bipolar:  # traced as b in {0, 1}; the thresholds of the first layer are adjusted below
    cur = [(f"$signed({{1'b0, model_inp[{i}]}})", 0, 1) for i in range(mw)]
    iw = mw
else:
    ab = idt.bitwidth()
    cur = [((f"$signed(model_inp[{i * ab} +: {ab}])" if idt.signed() else f"$signed({{1'b0, model_inp[{i * ab} +: {ab}]}})"),
            int(idt.min()), int(idt.max())) for i in range(mw)]
    iw = mw * ab
shift = None
for li, (kind, p) in enumerate(layers):
    nxt = []
    if kind == "matmul":
        shift = p.sum(axis=0) if bipolar and li == 0 else None
        for j in range(p.shape[1]):
            terms, lo, hi = [], 0, 0
            for i in np.nonzero(p[:, j])[0]:
                w = int(p[i, j])
                e, l, h = cur[i]
                terms.append((" - " if w < 0 else " + ") + (e if abs(w) == 1 else f"{abs(w)} * {e}"))
                lo, hi = lo + min(w * l, w * h), hi + max(w * l, w * h)
            bits = max(int(lo).bit_length() if lo >= 0 else int(-lo - 1).bit_length(), int(hi).bit_length()) + 1
            lines.append(f"\tlogic signed [{bits - 1}:0]  s{li}_{j};")
            lines.append(f"\talways_ff @(posedge clk)  s{li}_{j} <= {bits}'sd0{''.join(terms)};")
            nxt.append((f"s{li}_{j}", lo, hi))
    else:
        t = np.broadcast_to(p, (len(cur), p.shape[1]))
        if shift is not None:
            t = np.ceil((t + shift[:, None]) / 2)
            shift = None
        n = t.shape[1]
        bits = n.bit_length()
        for j in range(len(cur)):
            e, lo, hi = cur[j]
            cmp = []
            for k in range(n):
                v = int(t[j, k])
                cmp.append("1'b1" if v <= lo else "1'b0" if v > hi else f"({e} >= {v})")
            lines.append(f"\tlogic [{bits - 1}:0]  a{li}_{j};")
            lines.append(f"\talways_ff @(posedge clk)  a{li}_{j} <= " + " + ".join(f"{bits}'({c})" for c in cmp) + ";")
            nxt.append((f"$signed({{1'b0, a{li}_{j}}})", 0, n))
    cur = nxt
# outputs: one slot per element
if layers[-1][0] == "thresh":
    slot = layers[-1][1].shape[1].bit_length()
    outs = [e[len("$signed({1'b0, "):-2] for e, _, _ in cur]
else:
    slot = max(max(int(lo).bit_length() if lo >= 0 else int(-lo - 1).bit_length(), int(hi).bit_length()) + 1 for _, lo, hi in cur)
    outs = [f"{slot}'({e})" for e, _, _ in cur]
ow = slot * len(cur)
body = "\n".join(lines)
assign = "\n".join(f"\tassign model_out[{j * slot} +: {slot}] = {e};" for j, e in enumerate(outs))
(out / "fused_wrapper.sv").write_text(f"""module fused_wrapper(
	input	logic  clk,
	input	logic [{iw - 1}:0]  model_inp,
	output	logic [{ow - 1}:0]  model_out
);
{body}
{assign}
endmodule : fused_wrapper
""")
lat = len(layers)
iwb, owb = (iw + 7) // 8 * 8, (ow + 7) // 8 * 8
(out / "top.sv").write_text(f"""module top(
	input	logic  ap_clk,
	input	logic  ap_rst_n,
	input	logic [{iwb - 1}:0]  in0_V_TDATA,
	input	logic  in0_V_TVALID,
	output	logic  in0_V_TREADY,
	output	logic [{owb - 1}:0]  out0_V_TDATA,
	output	logic  out0_V_TVALID,
	input	logic  out0_V_TREADY
);
	uwire [{iw - 1}:0]  core_inp;
	uwire [{ow - 1}:0]  core_out;
	mvu_da_axi #(.INPUT_STREAM_WIDTH({iw}), .OUTPUT_STREAM_WIDTH({ow}), .CORE_LATENCY({lat})) inst (
		.ap_clk, .ap_rst_n,
		.s_axis_input_tdata(in0_V_TDATA), .s_axis_input_tvalid(in0_V_TVALID), .s_axis_input_tready(in0_V_TREADY),
		.m_axis_output_tdata(out0_V_TDATA), .m_axis_output_tvalid(out0_V_TVALID), .m_axis_output_tready(out0_V_TREADY),
		.core_inp, .core_out
	);
	fused_wrapper core(.clk(ap_clk), .model_inp(core_inp), .model_out(core_out));
endmodule : top
""")
(out / "files.txt").write_text("\n".join([str((out / "fused_wrapper.sv").resolve()), str((out / "top.sv").resolve()),
    "/mnt/data6/prj/finn_cli_fork/finn-rtllib/mvu_da/mvu_da_axi.sv"]) + "\n")
info = dict(model=sys.argv[1], latency_cycles=lat, stream_in=iw, stream_out=ow,
            nonzeros=[int((p != 0).sum()) for k, p in layers if k == "matmul"])
(out / "info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
