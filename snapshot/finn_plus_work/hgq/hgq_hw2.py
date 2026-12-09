"""Hardware for an HGQ checkpoint: trace with alkaid, pipeline, RTL simulation on test vectors,
place and route at 200 MHz.

usage: hgq_hw2.py CKPT.keras OUTDIR [--data jsc|unsw] [--variant da4ml|finn] [--stages N | --cutoff X] [--period NS] [--cost] [--nosyn]
  unsw: 593 one-bit inputs (declared as such to the tracer), one output, accuracy by the sign of the output
  stock: the solver defaults of the library (what da4ml does with the model)
  finn:  the options and passes of FINN+'s DA core (hard_dc=2, all decompositions, ternary adders)
"""
import json
import os
import re
import subprocess
import sys
os.environ["KERAS_BACKEND"] = "torch"
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
sys.path.insert(0, "/mnt/data6/prj/finn_cli_fork/src")
from pathlib import Path
import numpy as np
import torch
import keras
import hgq  # noqa: F401
from alkaid.converter import trace_model
from alkaid.trace import HWConfig, trace
from finn.custom_op.fpgadataflow.rtl import da_codegen as dc

torch.set_num_threads(2)
args = sys.argv[1:]
ck, out = args[0], Path(args[1]).resolve()
opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d  # noqa: E731
variant = opt("--variant", "finn")
ak = dc._import_alkaid()
model = keras.models.load_model(ck, compile=False)
data = opt("--data", "jsc")
if data == "unsw":
    u = np.load("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")["test"]
    d = dict(xte=u[:, :-1].astype(np.float32), yte=u[:, -1].astype(np.int64))
    kif = dict(inputs_kif=(0, 1, 0))
else:
    d = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
    kif = {}
ref_all = np.asarray(model.predict(d["xte"], batch_size=16600, verbose=0))
acc = float(((ref_all[:, 0] > 0) == d["yte"]).mean()) if data == "unsw" else float((ref_all.argmax(1) == d["yte"]).mean())
PASSES = lambda c: ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](c)), _skip_op8_cost=True)  # noqa: E731
if variant == "da4ml":  # the library's own RTL flow with the delay constraint of the da4ml paper
    inp, outp = trace_model(model, hwconf=HWConfig(1, 1, -1), solver_options={"hard_dc": 2}, **kif)
else:  # FINN+'s DA core: all decompositions searched as well
    inp, outp = trace_model(model, hwconf=HWConfig(1, 1, -1), solver_options={"hard_dc": 2, "search_all_decompose_dc": True}, **kif)
comb = PASSES(trace(inp, outp))
n = 2000
# the testbench finds the latency by the first expected output: it must differ from what the core shows while idle
idle = np.asarray(model.predict(np.zeros_like(d["xte"][:1]), verbose=0))[0]
first = int(np.argmax((ref_all[:n] != idle).any(1) & (ref_all[:n] != 0).any(1)))
if first:
    d = dict(d)
    d["xte"], ref_all = d["xte"].copy(), ref_all.copy()
    d["xte"][[0, first]], ref_all[[0, first]] = d["xte"][[first, 0]], ref_all[[first, 0]]
x = d["xte"][:n].astype(np.float64)
got = np.asarray(comb.predict(x)).reshape(n, -1)
info = dict(ckpt=Path(ck).name, data=data, variant=variant, accuracy=acc, matches_keras=bool(np.array_equal(got, ref_all[:n])), cost=float(comb.cost),
            depth=float(comb.latency[1]), ops=len(comb.ops))
out.mkdir(parents=True, exist_ok=True)
if "--cost" not in args:
    if "--cutoff" in args:  # per-stage adder delay budget, as da4ml and FINN+'s DA core derive it from the clock
        fsm = ak["to_pipeline"](comb, latency_cutoff=float(opt("--cutoff")), verbose=False)
    else:
        stages = int(opt("--stages", "3"))
        fsm = ak["to_pipeline"](comb, n_stages=stages, verbose=False)
    codes = ak["fsm_logic_gen"](fsm, "fused", print_latency=False)
    codes["fused_wrapper"] = ak["generate_io_wrapper"](fsm, "fused")
    src = Path(dc._primitive_source_dir())
    text = "\n".join(codes.values())
    for prim in dc.DA_PRIMITIVE_MODULES:
        if re.search(rf"(?<![\w$]){prim}\s*#\s*\(", text):
            codes[prim] = (src / f"{prim}.v").read_text()
    for name, code in codes.items():
        (out / f"{name}.v").write_text(code)
    ip, op = dc._padded_precision(fsm.inp_signals[0].precisions), dc._padded_precision(fsm.out_signals[0].precisions)
    isl, osl = int(sum(ip)), int(sum(op))
    iw, ow = int(fsm.inp_signals[0].size) * isl, int(fsm.out_signals[0].size) * osl
    (out / "top.sv").write_text(f"""module top(input logic clk, input logic [{iw - 1}:0] din, output logic [{ow - 1}:0] dout);
	fused_wrapper core(.clk(clk), .model_inp(din), .model_out(dout));
endmodule : top
""")
    (out / "files.txt").write_text("\n".join(str((out / f"{k}.v").resolve()) for k in sorted(codes)) + f"\n{(out / 'top.sv').resolve()}\n")
    # the inputs as the first quantiser of the model leaves them, in the common format of the input port
    xq = d["xte"][:n].astype(np.float64) if kif else np.asarray(model.layers[0].iq(torch.from_numpy(d["xte"][:n])).detach()).astype(np.float64)
    xi = np.round(xq * 2.0 ** ip[2]).astype(np.int64)
    yi = np.round(ref_all[:n].astype(np.float64) * 2.0 ** op[2]).astype(np.int64)
    assert np.array_equal(xi / 2.0 ** ip[2], xq) and np.array_equal(yi / 2.0 ** op[2], ref_all[:n]), "values do not fit the port formats"
    ins = [sum((int(e) & (2**isl - 1)) << (k * isl) for k, e in enumerate(r)) for r in xi]
    outs = [sum((int(e) & (2**osl - 1)) << (k * osl) for k, e in enumerate(r)) for r in yi]
    sim = out / "sim"
    sim.mkdir(exist_ok=True)
    (sim / "in.dat").write_text("\n".join(f"{e:x}" for e in ins) + "\n")
    (sim / "out.dat").write_text("\n".join(f"{e:x}" for e in outs) + "\n")
    tb = Path("/mnt/data6/finn_plus_work/jsc/sim.py").read_text()
    tb = tb[tb.index('(sim / "tb.sv").write_text(f"""') + len('(sim / "tb.sv").write_text(f"""'):tb.index('""")\nsrcs = ')]
    (sim / "tb.sv").write_text(eval('f"""' + tb + '"""'))
    srcs = (out / "files.txt").read_text().split()
    prj = [("sv" if s.endswith(".sv") else "verilog") + f" work {s}" for s in srcs] + [f"sv work {sim / 'tb.sv'}"]
    (sim / "sim.prj").write_text("\n".join(prj) + "\n")
    subprocess.run(["bash", "-c", f"cd {sim} && xvlog --relax -prj sim.prj > xvlog.log 2>&1 && xelab tb --relax -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 && xsim tbsim -R > xsim.log 2>&1"])
    log = (sim / "xsim.log").read_text() if (sim / "xsim.log").exists() else ""
    res = re.findall(r"RESULT latency (-?\d+) checked (\d+) errors (\d+)", log)
    info.update(stages=len(fsm.logic), in_bits=iw, out_bits=ow)
    if res:
        info.update(sim_latency=int(res[0][0]), sim_checked=int(res[0][1]), sim_errors=int(res[0][2]))
    if "--nosyn" not in args:
        syn = Path(str(out) + "_syn")
        period = float(opt("--period", "5.0"))
        subprocess.run(["/mnt/data6/finn_plus_work/latency/synth.sh", str(syn), "top", "clk", str(out / "files.txt"), str(period)], capture_output=True)
        if (syn / "wns.txt").exists():
            t = (syn / "util.rpt").read_text()
            row = lambda k: float(re.search(r"\|\s*" + re.escape(k) + r"\s*\|\s*([\d.]+)\s*\|", t).group(1))  # noqa: E731
            wns = float((syn / "wns.txt").read_text())
            info.update(LUT=int(row("CLB LUTs")), FF=int(row("CLB Registers")), DSP=int(row("DSPs")), fmax=round(1000 / (period - wns), 1), period=period)
(out / "info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
