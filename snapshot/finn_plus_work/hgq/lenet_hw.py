"""An HGQ LeNet-5 checkpoint (train_hgq2.py --data mnist) as hardware pieces of a streaming implementation.

The model is rebuilt as an exact fixed-point network in numpy and checked against Keras on the MNIST test set.
Every weight layer then becomes one adder graph for a single window (convolutions) or a single frame (dense
layers): inputs in the format of the layer's own input quantiser, outputs after ReLU in the format of the next
quantiser. The two convolution graphs are written as RTL, simulated on windows of test images, and placed and
routed; the dense layers get the solver cost only unless --dense is given.

usage: lenet_hw.py CKPT.keras OUTDIR [--nosyn] [--dense] [--convonly] [--period NS]
"""
import json
import math
import os
import re
import subprocess
import sys

os.environ["KERAS_BACKEND"] = "torch"
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
sys.path.insert(0, "/mnt/data6/prj/finn_cli_fork/src")
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import keras  # noqa: E402
import hgq  # noqa: E402, F401
from finn.custom_op.fpgadataflow.rtl import da_codegen as dc  # noqa: E402

torch.set_num_threads(4)
args = sys.argv[1:]
ck, out = args[0], Path(args[1]).resolve()
opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d  # noqa: E731
period = float(opt("--period", "5.0"))
ak = dc._import_alkaid()
SOLVER = {"hard_dc": 2, "search_all_decompose_dc": True}
PASSES = lambda c: ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](c)), _skip_op8_cost=True)  # noqa: E731
model = keras.models.load_model(ck, compile=False)
d = np.load("/mnt/data6/finn_plus_work/hgq/data/mnist.npz")
xte, yte = (d["xte"].astype(np.float32) / 256.0)[..., None], d["yte"].astype(np.int64)
ref = np.asarray(model.predict(xte, batch_size=2000, verbose=0), dtype=np.float64)


def npy(v):
    return np.asarray(keras.ops.convert_to_numpy(v), dtype=np.float64)


def kif_of(lay):
    """Sign, integer and fractional bits of a layer's input quantiser, in the shape it is stored in."""
    q = lay.iq.quantizer
    assert q.round_mode == "RND" and q.overflow_mode == "WRAP", (q.round_mode, q.overflow_mode)
    return tuple(np.round(npy(v)).astype(np.int64) for v in q.kif)


def quant(v, k, i, f):
    """Round to f fractional bits (half up) and wrap into k sign and i integer bits."""
    s = np.floor(v * 2.0**f + 0.5)
    lo, span = np.where(k > 0, -(2.0 ** (i + f)), 0.0), 2.0 ** (k + i + f)
    return np.where(k + i + f > 0, (s - lo) % span + lo, 0.0) / 2.0**f


def windows(x, kh, kw, same):
    if same:
        x = np.pad(x, ((0, 0), (kh // 2, kh // 2), (kw // 2, kw // 2), (0, 0)))
    w = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(1, 2))  # N, H, W, C, kh, kw
    return np.ascontiguousarray(w.transpose(0, 1, 2, 4, 5, 3)).reshape(*w.shape[:3], -1)  # N, H, W, kh*kw*C


# ------------------------------------------------------------------ the exact network, layer by layer
v = xte.astype(np.float64)
steps = []  # weight layers: name, input samples (rows), per-input kif, W, b, relu, raw outputs
for lay in model.layers:
    kind = type(lay).__name__
    if kind == "Flatten":
        v = v.reshape(len(v), -1)
        continue
    k, i, f = kif_of(lay)
    v = quant(v, k, i, f)
    if kind in ("QMaxPool2D", "QMaxPooling2D"):
        n, h, w, c = v.shape
        v = v.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))
        steps.append(dict(kind="pool", name=lay.name, kif=(k, i, f)))
        continue
    relu = lay.activation is not None and lay.activation.__name__ == "relu"
    if kind == "QConv2D":
        W = npy(lay.qkernel)
        kh, kw, cin, cout = W.shape
        rows = windows(v, kh, kw, lay.padding == "same")
        fmt = tuple(np.tile(np.broadcast_to(e, (1, 1, 1, cin)).reshape(cin), kh * kw) for e in (k, i, f))
        W = W.reshape(kh * kw * cin, cout)
    else:
        W, rows = npy(lay.qkernel), v
        fmt = tuple(np.broadcast_to(e, (1, W.shape[0])).reshape(-1) for e in (k, i, f))
    b = npy(lay.qbias) if lay.use_bias else np.zeros(W.shape[1])
    v = rows @ W + b
    if relu:
        v = np.maximum(v, 0)
    steps.append(dict(kind=kind, name=lay.name, kif=fmt, W=W, b=b, relu=relu, rows=rows.reshape(-1, W.shape[0]), shape=v.shape, in_kif=(k, i, f)))
acc = float((ref.argmax(1) == yte).mean())
exact = bool(np.array_equal(v, ref))
info = dict(ckpt=Path(ck).name, accuracy=acc, matches_keras=exact, max_abs_diff=float(np.abs(v - ref).max()), agree=float((v.argmax(1) == ref.argmax(1)).mean()), layers=[])
print(json.dumps({k: info[k] for k in ("ckpt", "accuracy", "matches_keras", "max_abs_diff", "agree")}), flush=True)
out.mkdir(parents=True, exist_ok=True)


def next_quant(idx):
    """The quantiser that reads the output of weight layer idx: per output element (k, i, f), or None for the last layer."""
    nxt = steps[idx + 1] if idx + 1 < len(steps) else None
    if nxt is None:
        return None
    n_out = steps[idx]["W"].shape[1]
    k, i, f = nxt["kif"] if nxt["kind"] == "pool" else nxt["in_kif"]
    if nxt["kind"] == "pool" or nxt["kind"] == "QConv2D":
        return tuple(np.broadcast_to(e, (1, 1, 1, n_out)).reshape(n_out) for e in (k, i, f))
    return tuple(np.broadcast_to(e, (1, n_out)).reshape(n_out) for e in (k, i, f))


def build(name, x_kif, W, b, relu, q):
    k, i, f = (np.asarray(e, dtype=np.int64) for e in x_kif)
    inp = ak["FVArray"].from_kif(k, i, f, ak["HWConfig"](1, 1, -1), 0.0, SOLVER)
    y = inp @ W.astype(np.float64) + b
    if relu:
        y = y.relu()
    if q is not None:
        y = y.quantize(k=q[0], i=q[1], f=q[2], overflow_mode="WRAP", round_mode="RND")
    return PASSES(ak["trace"](inp, y))


def rtl(comb, name, xs, ys):
    """Pipelined RTL of one graph, RTL simulation on (xs, ys), place and route. Returns the measured numbers."""
    hw = out / name
    hw.mkdir(exist_ok=True)
    stages = max(1, math.ceil(float(comb.latency[1]) / 9.0))
    fsm = ak["to_pipeline"](comb, n_stages=stages, verbose=False)
    codes = ak["fsm_logic_gen"](fsm, "fused", print_latency=False)
    codes["fused_wrapper"] = ak["generate_io_wrapper"](fsm, "fused")
    src = Path(dc._primitive_source_dir())
    text = "\n".join(codes.values())
    for prim in dc.DA_PRIMITIVE_MODULES:
        if re.search(rf"(?<![\w$]){prim}\s*#\s*\(", text):
            codes[prim] = (src / f"{prim}.v").read_text()
    for nm, code in codes.items():
        (hw / f"{nm}.v").write_text(code)
    ip, op = dc._padded_precision(fsm.inp_signals[0].precisions), dc._padded_precision(fsm.out_signals[0].precisions)
    isl, osl = int(sum(ip)), int(sum(op))
    iw, ow = int(fsm.inp_signals[0].size) * isl, int(fsm.out_signals[0].size) * osl
    (hw / "top.sv").write_text(f"""module top(input logic clk, input logic [{iw - 1}:0] din, output logic [{ow - 1}:0] dout);
	fused_wrapper core(.clk(clk), .model_inp(din), .model_out(dout));
endmodule : top
""")
    (hw / "files.txt").write_text("\n".join(str((hw / f"{k}.v").resolve()) for k in sorted(codes)) + f"\n{(hw / 'top.sv').resolve()}\n")
    res = dict(stages=len(fsm.logic), in_bits=iw, out_bits=ow)
    n = len(xs)
    xi, yi = np.round(xs * 2.0 ** ip[2]).astype(np.int64), np.round(ys * 2.0 ** op[2]).astype(np.int64)
    assert np.array_equal(xi / 2.0 ** ip[2], xs) and np.array_equal(yi / 2.0 ** op[2], ys), "values do not fit the port formats"
    ins = [sum((int(e) & (2**isl - 1)) << (k * isl) for k, e in enumerate(r)) for r in xi]
    outs = [sum((int(e) & (2**osl - 1)) << (k * osl) for k, e in enumerate(r)) for r in yi]
    sim = hw / "sim"
    sim.mkdir(exist_ok=True)
    (sim / "in.dat").write_text("\n".join(f"{e:x}" for e in ins) + "\n")
    (sim / "out.dat").write_text("\n".join(f"{e:x}" for e in outs) + "\n")
    tb = Path("/mnt/data6/finn_plus_work/jsc/sim.py").read_text()
    tb = tb[tb.index('(sim / "tb.sv").write_text(f"""') + len('(sim / "tb.sv").write_text(f"""'):tb.index('""")\nsrcs = ')]
    (sim / "tb.sv").write_text(eval('f"""' + tb + '"""'))
    srcs = (hw / "files.txt").read_text().split()
    prj = [("sv" if s.endswith(".sv") else "verilog") + f" work {s}" for s in srcs] + [f"sv work {sim / 'tb.sv'}"]
    (sim / "sim.prj").write_text("\n".join(prj) + "\n")
    subprocess.run(["bash", "-c", f"cd {sim} && xvlog --relax -prj sim.prj > xvlog.log 2>&1 && xelab tb --relax -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 && xsim tbsim -R > xsim.log 2>&1"])
    log = (sim / "xsim.log").read_text() if (sim / "xsim.log").exists() else ""
    r = re.findall(r"RESULT latency (-?\d+) checked (\d+) errors (\d+)", log)
    if r:
        res.update(sim_latency=int(r[0][0]), sim_checked=int(r[0][1]), sim_errors=int(r[0][2]))
    if "--nosyn" not in args:
        syn = Path(str(hw) + "_syn")
        subprocess.run(["/mnt/data6/finn_plus_work/latency/synth.sh", str(syn), "top", "clk", str(hw / "files.txt"), str(period)], capture_output=True)
        if (syn / "wns.txt").exists():
            t = (syn / "util.rpt").read_text()
            row = lambda k: float(re.search(r"\|\s*" + re.escape(k) + r"\s*\|\s*([\d.]+)\s*\|", t).group(1))  # noqa: E731
            wns = float((syn / "wns.txt").read_text())
            res.update(LUT=int(row("CLB LUTs")), FF=int(row("CLB Registers")), DSP=int(row("DSPs")), fmax=round(1000 / (period - wns), 1))
    return res


rng = np.random.default_rng(0)
weight_steps = [s for s in steps if s["kind"] != "pool"]
for s in weight_steps:
    idx = steps.index(s)
    if s["kind"] != "QConv2D" and "--convonly" in args:
        continue
    q = next_quant(idx)
    # a signed one-bit input (values 0 and -2**i) is declared as the unsigned bit it is, with the sign moved into
    # the weights: the tracer's table path for one-bit inputs does not take signed ones
    k_in, i_in, f_in = s["kif"]
    one = (k_in == 1) & (i_in + f_in == 0)
    sign = np.where(one, -1.0, 1.0)
    s["kif"] = (np.where(one, 0, k_in), np.where(one, i_in + 1, i_in), f_in)
    W = s["W"] * sign[:, None]
    comb = build(s["name"], s["kif"], W, s["b"], s["relu"], q)
    rows = s["rows"] * sign
    # the most frequent windows are all zero: take a sample with content where there is any
    busy = np.flatnonzero(np.abs(rows).sum(1) > 0)
    pick = rng.choice(busy if len(busy) >= 2000 else len(rows), 2000, replace=False)
    xs = rows[pick]
    ys = xs @ W + s["b"]
    if s["relu"]:
        ys = np.maximum(ys, 0)
    if q is not None:
        ys = quant(ys, *q)
    # the testbench finds the latency by the first expected output: it must differ from what the core shows while idle
    idle = np.maximum(s["b"], 0) if s["relu"] else s["b"]
    idle = quant(idle, *q) if q is not None else idle
    first = int(np.argmax((ys != idle).any(1) & (ys != 0).any(1)))
    xs[[0, first]], ys[[0, first]] = xs[[first, 0]], ys[[first, 0]]
    got = np.asarray(comb.predict(xs)).reshape(len(xs), -1)
    bits = np.maximum(s["kif"][0] + s["kif"][1] + s["kif"][2], 0)
    rec = dict(name=s["name"], kind=s["kind"], inputs=int(W.shape[0]), outputs=int(W.shape[1]), nonzeros=int((W != 0).sum()),
               used_inputs=int(((np.abs(W).sum(1) > 0) & (bits > 0)).sum()), used_outputs=int((np.abs(W).sum(0) > 0).sum()),
               mean_in_bits=float(bits.mean()), cost=float(comb.cost), depth=float(comb.latency[1]), graph_exact=bool(np.array_equal(got, ys)))
    if s["kind"] == "QConv2D" or "--dense" in args:
        rec.update(rtl(comb, s["name"], xs, ys))
    info["layers"].append(rec)
    print(json.dumps(rec), flush=True)
(out / "info.json").write_text(json.dumps(info, indent=1))
