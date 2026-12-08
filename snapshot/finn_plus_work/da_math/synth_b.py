"""B, checked in Vivado: Verilog of the variants for out-of-context synthesis.

  synth_b.py layer0 VARIANT OUTDIR   UNSW-NB15 layer 0 alone (600 one-bit inputs x 64 outputs)
      VARIANT: off      alkaid without tables (solver option binary_lut off)
               default  alkaid as it is (binary_lut on: tables of 6 one-bit inputs per output)
               shared4  shared partial-sum tables over groups of 4 inputs grouped by overlap
                        (lutda_alkaid.shared_tables / by_overlap)
  synth_b.py fused BINARY_LUT OUTDIR  the whole fused UNSW network as latency/fused.py builds
      it, with the solver option binary_lut on or off (fused.py itself is run unchanged; the
      option is added to the solver options it hands to alkaid)

Both write the same files as fused.py: the pipelined core (5 ns, the latency cutoff of FINN's
DA core), the stream wrapper top.sv, files.txt for latency/synth.sh, and info.json with the
solver cost and the bit-exact check against numpy.
"""
import json
import re
import runpy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from finn.custom_op.fpgadataflow.rtl import da_codegen as dc  # noqa: E402

CLK_NS = 5.0
MODEL = "/mnt/data6/finn_plus_work/latency/cybsec_trained_int.onnx"
FUSED = "/mnt/data6/finn_plus_work/latency/fused.py"
AXI = "/mnt/data6/prj/finn_cli_fork/finn-rtllib/mvu_da/mvu_da_axi.sv"


def with_binary_lut(on: bool) -> None:
    """Add binary_lut to the solver options of every FVArray built from now on."""
    from alkaid.trace.fixed_variable_array import FVArray

    orig = FVArray.from_kif

    def from_kif(k, i, f, hwconf=(1, 1, -1), latency=0.0, solver_options=None):
        opts = dict(solver_options or {})
        opts["binary_lut"] = on
        return orig(k, i, f, hwconf, latency, opts)

    FVArray.from_kif = staticmethod(from_kif)


def emit(comb, out: Path, info: dict) -> dict:
    """Pipeline the graph and write the core, the stream wrapper and the file list (as fused.py)."""
    ak = dc._import_alkaid()
    cut = dc.latency_cutoff_from_clk(CLK_NS)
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
    ip, op = dc._padded_precision(inp_sig.precisions), dc._padded_precision(out_sig.precisions)
    iw, ow = int(inp_sig.size) * int(sum(ip)), int(out_sig.size) * int(sum(op))
    lat = int(out_sig.schedule.bias)
    info.update(
        clk_ns=CLK_NS, cost=float(comb.cost), ops=len(comb.ops),
        opcodes={int(c): int(sum(o.opcode == c for o in comb.ops)) for c in sorted({o.opcode for o in comb.ops})},
        depth=float(comb.latency[1]), latency_cutoff=float(cut), latency_cycles=lat, stages=len(fsm.logic),
        stream_in=iw, stream_out=ow,
    )
    iwb, owb = (iw + 7) // 8 * 8, (ow + 7) // 8 * 8
    (out / "top.sv").write_text(f"""// The core behind the stream wrapper of FINN's DA core.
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
	mvu_da_axi #(.INPUT_STREAM_WIDTH({iw}), .OUTPUT_STREAM_WIDTH({ow}), .CORE_LATENCY({lat})) inst (
		.ap_clk, .ap_rst_n,
		.s_axis_input_tdata(in0_V_TDATA), .s_axis_input_tvalid(in0_V_TVALID), .s_axis_input_tready(in0_V_TREADY),
		.m_axis_output_tdata(out0_V_TDATA), .m_axis_output_tvalid(out0_V_TVALID), .m_axis_output_tready(out0_V_TREADY),
		.core_inp, .core_out
	);
	fused_wrapper core(.clk(ap_clk), .model_inp(core_inp), .model_out(core_out));
endmodule : top
""")
    (out / "files.txt").write_text("\n".join([str((out / f"{n}.v").resolve()) for n in sorted(codes)]
                                             + [str((out / "top.sv").resolve()), AXI]) + "\n")
    (out / "info.json").write_text(json.dumps(info, indent=1))
    return info


def layer0(variant: str, out: Path) -> None:
    import lutda_alkaid as la
    from exact_simplify import load

    ak = dc._import_alkaid()
    _, layers = load(MODEL)
    w = layers[0][1]
    mw = w.shape[0]
    opts = dict(la.BASE)
    if variant == "off":
        opts["binary_lut"] = False
        build = lambda x: x @ w.astype(np.float32)  # noqa: E731
    elif variant == "default":
        build = lambda x: x @ w.astype(np.float32)  # noqa: E731
    elif variant == "shared4":
        build = la.shared_tables(w, la.by_overlap(w, 4))
    else:
        raise SystemExit(f"unknown variant {variant}")
    inp = ak["FVArray"].from_kif(np.zeros(mw, int), np.ones(mw, int), np.zeros(mw, int), ak["HWConfig"](1, 1, -1), 0.0, opts)
    t0 = time.time()
    comb = ak["trace"](inp, build(inp))
    comb = ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](comb)), _skip_op8_cost=True)
    x = np.random.default_rng(0).integers(0, 2, (2000, mw)).astype(np.float64)
    ok = bool(np.array_equal(np.asarray(comb.predict(x), dtype=np.float64).reshape(2000, -1), x @ w))
    info = dict(design=f"UNSW layer 0, {variant}", shape=list(w.shape), matches_numpy=ok, solve_s=round(time.time() - t0, 1))
    print(json.dumps(emit(comb, out, info), indent=1))


def fused(on: bool, out: Path) -> None:
    with_binary_lut(on)
    sys.argv = [FUSED, MODEL, str(out), str(CLK_NS)]
    runpy.run_path(FUSED, run_name="__main__")
    info = json.loads((out / "info.json").read_text())
    info["binary_lut"] = on
    (out / "info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    mode, arg, outdir = sys.argv[1:4]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    if mode == "layer0":
        layer0(arg, out)
    elif mode == "fused":
        fused(arg == "on", out)
    else:
        raise SystemExit(__doc__)
