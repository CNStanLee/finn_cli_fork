"""Fuse a whole MLP (MatMul / MultiThreshold chain with integer weights) into one pipelined
adder graph with the solver FINN+ uses for its DA core, check it against numpy, and write
the Verilog.

usage: fused.py MODEL_int.onnx OUTDIR [CLK_NS]
A threshold layer is traced as its comparisons: activation = number of thresholds reached.
"""
import sys
import json
import re
import time
from pathlib import Path
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper

from finn.custom_op.fpgadataflow.rtl import da_codegen as dc

model = ModelWrapper(sys.argv[1])
out = Path(sys.argv[2])
clk_ns = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
ENCODE = "--popcount" not in sys.argv  # thermometer code to binary by logic instead of adders
out.mkdir(parents=True, exist_ok=True)
ak = dc._import_alkaid()
idt = model.get_tensor_datatype(model.graph.input[0].name)
BIPOLAR = idt.get_canonical_name() == "BIPOLAR"  # traced as b in {0, 1}, the input being 2b - 1

layers = []
for node in model.graph.node:
    if node.op_type == "MatMul":
        layers.append(("matmul", model.get_initializer(node.input[1]).astype(np.float64)))
    elif node.op_type == "MultiThreshold":
        thr = np.ceil(model.get_initializer(node.input[1]).astype(np.float64))
        layers.append(("thresh", thr))
    else:
        raise SystemExit(f"unsupported node {node.op_type}")
mw = layers[0][1].shape[0]


def reference(x):
    if BIPOLAR:
        x = 2 * x - 1
    for kind, p in layers:
        if kind == "matmul":
            x = x @ p
        else:
            t = np.broadcast_to(p, (x.shape[1], p.shape[1]))
            x = (x[:, :, None] >= t[None]).sum(axis=2).astype(np.float64)
    return x


def build(parts):
    """Trace the given layers into one combinational graph."""
    k, i, f = dc._input_kif(idt, mw) if parts is layers else None
    hw = ak["HWConfig"](1, 1, -1)
    inp = ak["FVArray"].from_kif(k, i, f, hw, 0.0, {"hard_dc": 2, "search_all_decompose_dc": True})
    x = inp
    shift = None
    for pos, (kind, p) in enumerate(parts):
        if kind == "matmul":
            x = x @ p.astype(np.float32)
            # W(2b - 1) >= t  <=>  Wb >= ceil((t + sum of the column) / 2)
            shift = p.sum(axis=0) if BIPOLAR and pos == 0 else None
        else:
            t = np.broadcast_to(p, (x.shape[0], p.shape[1]))
            if shift is not None:
                t = np.ceil((t + shift[:, None]) / 2)
                shift = None
            n = t.shape[1]
            c = [None] + [x >= t[:, j] for j in range(n)]  # c[j]: at least j thresholds reached
            abits = (n + 1).bit_length() - 1
            if ENCODE and n == 2**abits - 1:
                acc = None
                for k in range(abits):
                    bit, m = None, 1
                    while m * 2**k <= n:
                        hi = (m + 1) * 2**k
                        term = c[m * 2**k] & ~c[hi] if hi <= n else c[m * 2**k]
                        bit = term if bit is None else bit | term
                        m += 2
                    acc = bit if acc is None else acc | (bit * float(2**k))
            else:
                acc = c[1]
                for j in range(2, n + 1):
                    acc = acc + c[j]
            x = acc
    comb = ak["trace"](inp, x)
    comb = ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](comb)), _skip_op8_cost=True)
    return comb


t0 = time.time()
comb = build(layers)
solve_s = time.time() - t0
rng = np.random.default_rng(1)
lo, hi = (0, 1) if BIPOLAR else (idt.min(), idt.max())
x = rng.integers(lo, hi + 1, size=(2000, mw)).astype(np.float64)
ref = reference(x)
got = np.asarray(comb.predict(x), dtype=np.float64).reshape(ref.shape)
ok = bool(np.array_equal(got, ref))

cut = dc.latency_cutoff_from_clk(clk_ns)
fsm = ak["to_pipeline"](comb, latency_cutoff=float(cut), verbose=False)
top = "fused"
codes = ak["fsm_logic_gen"](fsm, top, print_latency=False)
codes[f"{top}_wrapper"] = ak["generate_io_wrapper"](fsm, top)
src = Path(dc._primitive_source_dir())
text = "\n".join(codes.values())
for p in dc.DA_PRIMITIVE_MODULES:
    if re.search(rf"(?<![\w$]){p}\s*#\s*\(", text):
        codes[p] = (src / f"{p}.v").read_text()
for name, code in codes.items():
    (out / f"{name}.v").write_text(code)
inp_sig, out_sig = fsm.inp_signals[0], fsm.out_signals[0]
info = dict(
    model=sys.argv[1], clk_ns=clk_ns, matches_numpy=ok, solve_s=round(solve_s, 1),
    cost=float(comb.cost), ops=len(comb.ops),
    adders=int(sum(op.opcode in (0, 1, 4, 11) for op in comb.ops)),
    opcodes={int(c): int(sum(op.opcode == c for op in comb.ops)) for c in sorted({op.opcode for op in comb.ops})},
    depth=float(comb.latency[1]), latency_cutoff=float(cut),
    latency_cycles=int(out_sig.schedule.bias), stages=len(fsm.logic),
    inp_precisions=str(dc._padded_precision(inp_sig.precisions)), inp_size=int(inp_sig.size),
    out_precisions=str(dc._padded_precision(out_sig.precisions)), out_size=int(out_sig.size),
    files=sorted(f"{n}.v" for n in codes),
)
ip, op = dc._padded_precision(inp_sig.precisions), dc._padded_precision(out_sig.precisions)
iw, ow = int(inp_sig.size) * int(sum(ip)), int(out_sig.size) * int(sum(op))
info.update(stream_in=iw, stream_out=ow, zero_fraction=[round(float(np.mean(p == 0)), 3) for k, p in layers if k == "matmul"])
iwb, owb = (iw + 7) // 8 * 8, (ow + 7) // 8 * 8
(out / "top.sv").write_text(f"""// The fused network behind the stream wrapper of FINN's DA core.
module top(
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
	mvu_da_axi #(.INPUT_STREAM_WIDTH({iw}), .OUTPUT_STREAM_WIDTH({ow}), .CORE_LATENCY({info['latency_cycles']})) inst (
		.ap_clk, .ap_rst_n,
		.s_axis_input_tdata(in0_V_TDATA), .s_axis_input_tvalid(in0_V_TVALID), .s_axis_input_tready(in0_V_TREADY),
		.m_axis_output_tdata(out0_V_TDATA), .m_axis_output_tvalid(out0_V_TVALID), .m_axis_output_tready(out0_V_TREADY),
		.core_inp, .core_out
	);
	fused_wrapper core(.clk(ap_clk), .model_inp(core_inp), .model_out(core_out));
endmodule : top
""")
(out / "files.txt").write_text("\n".join([str((out / f"{n}.v").resolve()) for n in sorted(codes)] + [str((out / "top.sv").resolve()),
    "/mnt/data6/prj/finn_cli_fork/finn-rtllib/mvu_da/mvu_da_axi.sv"]) + "\n")
(out / "info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
