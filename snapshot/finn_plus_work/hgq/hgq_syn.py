"""An HGQ checkpoint as an exact integer network, and as behavioural Verilog with constant
weights that is left to the synthesiser (instead of the adder graph of da4ml / alkaid).
Checks the integer network against Keras, simulates the RTL, places and routes at 200 MHz.

usage: hgq_syn.py CKPT.keras OUTDIR [--regs 0,1,2] [--nosyn]
"""
import json
import os
import re
import subprocess
import sys
os.environ["KERAS_BACKEND"] = "torch"
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
import keras
import hgq  # noqa: F401

torch.set_num_threads(2)
args = sys.argv[1:]
ck, out = args[0], Path(args[1]).resolve()
opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d  # noqa: E731
model = keras.models.load_model(ck, compile=False)
d = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
L = []
for lay in model.layers:
    k, i, f = (np.round(np.asarray(keras.ops.convert_to_numpy(v), dtype=np.float64)).astype(np.int64).ravel() for v in lay.iq.quantizer.kif)
    assert lay.iq.quantizer.round_mode == "RND" and lay.iq.quantizer.overflow_mode == "WRAP"
    L.append(dict(k=k, i=i, f=f, W=np.asarray(lay.qkernel.detach(), dtype=np.float64), b=np.asarray(lay.qbias.detach(), dtype=np.float64),
                  relu=lay.activation is not None and lay.activation.__name__ == "relu"))


def quant(v, k, i, f):
    """Round to f fractional bits (half up) and wrap into k sign and i integer bits."""
    s = np.floor(v * 2.0**f + 0.5)
    lo, span = np.where(k > 0, -(2.0 ** (i + f)), 0.0), 2.0 ** (k + i + f)
    return np.where(k + i + f > 0, (s - lo) % span + lo, 0.0) / 2.0**f


def forward(x):
    v = x.astype(np.float64)
    for l in L:
        v = quant(v, l["k"], l["i"], l["f"]) @ l["W"] + l["b"]
        if l["relu"]:
            v = np.maximum(v, 0)
    return v


ref = np.asarray(model.predict(d["xte"], batch_size=16600, verbose=0), dtype=np.float64)
mine = forward(d["xte"])
info = dict(ckpt=Path(ck).name, variant="syn", accuracy=float((ref.argmax(1) == d["yte"]).mean()), matches_keras=bool(np.array_equal(mine, ref)),
            nonzeros=[int((l["W"] != 0).sum()) for l in L], mean_input_bits=[float(np.maximum(l["k"] + l["i"] + l["f"], 0).mean()) for l in L])
assert info["matches_keras"], "the integer network differs from the Keras model"


def frac_bits(v):
    fr = Fraction(float(v)).limit_denominator(1 << 40)
    return max(fr.denominator.bit_length() - 1, 0)


regs = [int(r) for r in opt("--regs", ",".join(str(i) for i in range(len(L) - 1))).split(",") if r != ""]
lines = []
k0, i0, f0 = L[0]["k"], L[0]["i"], L[0]["f"]
slot = int(max(1, (k0 + i0 + f0).max()))
cur = []  # (expression, fractional bits, lo, hi) of every element, None if it has no bits
for j in range(len(k0)):
    w = int(k0[j] + i0[j] + f0[j])
    if w <= 0:
        cur.append(None); continue
    e = f"$signed(xr[{j * slot} +: {w}])" if k0[j] else f"$signed({{1'b0, xr[{j * slot} +: {w}]}})"
    cur.append((e, int(f0[j]), -(1 << (w - 1)) if k0[j] else 0, (1 << (w - 1)) - 1 if k0[j] else (1 << w) - 1))
outs, FAo = [], 0
for li, l in enumerate(L):
    last = li == len(L) - 1
    nxt = []
    for n in range(l["W"].shape[1]):
        terms = [(j, l["W"][j, n]) for j in range(l["W"].shape[0]) if l["W"][j, n] != 0 and cur[j] is not None]
        if not last and not (L[li + 1]["k"][n] + L[li + 1]["i"][n] + L[li + 1]["f"][n] > 0):
            nxt.append(None); continue
        fa = max([frac_bits(w) + cur[j][1] for j, w in terms] + [frac_bits(l["b"][n])])
        const = int(round(l["b"][n] * 2**fa))
        expr, lo, hi = [], const, const
        for j, w in terms:
            c = int(round(w * 2 ** (fa - cur[j][1])))
            e, _, xl, xh = cur[j]
            expr.append((" - " if c < 0 else " + ") + (e if abs(c) == 1 else f"{abs(c)} * {e}"))
            lo, hi = lo + min(c * xl, c * xh), hi + max(c * xl, c * xh)
        bits = max(int(lo).bit_length() if lo >= 0 else int(-lo - 1).bit_length(), int(hi).bit_length()) + 1
        lines.append(f"\tuwire signed [{bits - 1}:0]  s{li}_{n} = {bits}'sd0{' - ' if const < 0 else ' + '}{abs(const)}{''.join(expr)};")
        if last:
            outs.append((f"s{li}_{n}", fa, bits)); FAo = max(FAo, fa); continue
        k2, i2, f2 = (int(L[li + 1][q][n]) for q in "kif")
        w2, sh = k2 + i2 + f2, fa - f2
        r = f"(s{li}_{n}[{bits - 1}] ? {bits + 1}'sd0 : {{1'b0, s{li}_{n}}})" if l["relu"] else f"{bits + 1}'(s{li}_{n})"
        t = f"(({r} + {bits + 1}'sd{1 << (sh - 1)}) >>> {sh})" if sh > 0 else f"({r} <<< {-sh})"
        kind = "logic" if li in regs else "uwire"
        lines.append(f"\t{kind} [{w2 - 1}:0]  a{li}_{n};")
        lines.append(f"\talways_ff @(posedge clk)  a{li}_{n} <= {w2}'({t});" if li in regs else f"\tassign  a{li}_{n} = {w2}'({t});")
        nxt.append((f"$signed(a{li}_{n})" if k2 else f"$signed({{1'b0, a{li}_{n}}})", f2, -(1 << (w2 - 1)) if k2 else 0, (1 << (w2 - 1)) - 1 if k2 else (1 << w2) - 1))
    cur = nxt
oslot = max(b + FAo - fa for _, fa, b in outs)
for n, (e, fa, b) in enumerate(outs):
    lines.append(f"\talways_ff @(posedge clk)  dout[{n * oslot} +: {oslot}] <= {oslot}'({e}) <<< {FAo - fa};")
iw, ow = slot * len(k0), oslot * len(outs)
out.mkdir(parents=True, exist_ok=True)
body = "\n".join(lines)
(out / "top.sv").write_text(f"""module top(input logic clk, input logic [{iw - 1}:0] din, output logic [{ow - 1}:0] dout);
	logic [{iw - 1}:0]  xr;
	always_ff @(posedge clk)  xr <= din;
{body}
endmodule : top
""")
(out / "files.txt").write_text(f"{(out / 'top.sv').resolve()}\n")
n = 2000
xq = quant(d["xte"][:n].astype(np.float64), k0, i0, f0)
xi = np.round(xq * 2.0**f0).astype(np.int64)
yi = np.round(ref[:n] * 2.0**FAo).astype(np.int64)
ins = [sum((int(e) & (2**slot - 1)) << (j * slot) for j, e in enumerate(r)) for r in xi]
exp = [sum((int(e) & (2**oslot - 1)) << (j * oslot) for j, e in enumerate(r)) for r in yi]
sim = out / "sim"
sim.mkdir(exist_ok=True)
(sim / "in.dat").write_text("\n".join(f"{e:x}" for e in ins) + "\n")
(sim / "out.dat").write_text("\n".join(f"{e:x}" for e in exp) + "\n")
tb = Path("/mnt/data6/finn_plus_work/jsc/sim.py").read_text()
tb = tb[tb.index('(sim / "tb.sv").write_text(f"""') + len('(sim / "tb.sv").write_text(f"""'):tb.index('""")\nsrcs = ')]
(sim / "tb.sv").write_text(eval('f"""' + tb + '"""'))
(sim / "sim.prj").write_text(f"sv work {out / 'top.sv'}\nsv work {sim / 'tb.sv'}\n")
subprocess.run(["bash", "-c", f"cd {sim} && xvlog --relax -prj sim.prj > xvlog.log 2>&1 && xelab tb --relax -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 && xsim tbsim -R > xsim.log 2>&1"])
log = (sim / "xsim.log").read_text() if (sim / "xsim.log").exists() else (sim / "xvlog.log").read_text()[-400:]
res = re.findall(r"RESULT latency (-?\d+) checked (\d+) errors (\d+)", log)
info.update(regs=regs, in_bits=iw, out_bits=ow)
if res:
    info.update(sim_latency=int(res[0][0]), sim_checked=int(res[0][1]), sim_errors=int(res[0][2]))
else:
    info["sim_log"] = log[-300:]
if "--nosyn" not in args:
    syn = Path(str(out) + "_syn")
    subprocess.run(["/mnt/data6/finn_plus_work/latency/synth.sh", str(syn), "top", "clk", str(out / "files.txt"), "5.0"], capture_output=True)
    if (syn / "wns.txt").exists():
        t = (syn / "util.rpt").read_text()
        row = lambda k: float(re.search(r"\|\s*" + re.escape(k) + r"\s*\|\s*([\d.]+)\s*\|", t).group(1))  # noqa: E731
        wns = float((syn / "wns.txt").read_text())
        info.update(LUT=int(row("CLB LUTs")), FF=int(row("CLB Registers")), DSP=int(row("DSPs")), fmax=round(1000 / (5.0 - wns), 1))
(out / "info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
