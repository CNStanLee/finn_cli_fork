"""Whole-network hardware for an integer MLP exported by train.py: one pipelined combinational
graph, activations as shift and saturate (the thresholds are equally spaced by a power of two).

usage: gen.py NET.npz OUTDIR [--mode da|syn] [--stages N | --cutoff X] [--regs 0,1,3] [--cost]
  da:  adder graph by the solver of FINN+'s DA core (alkaid), pipelined into N stages
  syn: constant weights in behavioural Verilog, left to synthesis; registers after the layers in --regs
"""
import sys
import json
import re
from pathlib import Path
import numpy as np

args = sys.argv[1:]
net, out = np.load(args[0]), Path(args[1])
opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d  # noqa: E731
mode = opt("--mode", "da")
ib, ab, L = int(net["ib"]), int(net["ab"]), int(net["n"])
W = [net[f"w{i}"].astype(np.int64) for i in range(L)]
B = [net[f"b{i}"].astype(np.int64) for i in range(L)]
S = [int(s) for s in net["shifts"]]
AMAX = 2**ab - 1
# low bits dropped from every input feature and from the activation of every neuron (trim.py)
IT = net["in_trim"].astype(np.int64) if "in_trim" in net else np.zeros(W[0].shape[1], dtype=np.int64)
TR = [net[f"trim{i}"].astype(np.int64) if f"trim{i}" in net else np.zeros(W[i].shape[0], dtype=np.int64) for i in range(L - 1)]


def act(v, s, t=0):
    return np.clip((v + (1 << (s + t - 1))) >> (s + t), 0, AMAX >> t) << t


def forward(x, W=W, B=B):
    v = (x.astype(np.int64) >> IT) << IT
    for i in range(L):
        v = v @ W[i].T + B[i]
        if i < L - 1:
            v = act(v, S[i], TR[i])
    return v


# fold away the neurons that are constant (no input weights) or unused (no output weights)
W, B = [w.copy() for w in W], [b.copy() for b in B]
changed = True
while changed:
    changed = False
    for i in range(L - 1):
        dead_out = ~(W[i + 1] != 0).any(axis=0)
        if (W[i][dead_out] != 0).any():
            W[i][dead_out] = 0; changed = True
        const = ~(W[i] != 0).any(axis=1) & (W[i + 1] != 0).any(axis=0)
        if const.any():
            B[i + 1] += W[i + 1][:, const] @ act(B[i][const], S[i], TR[i][const])
            W[i + 1][:, const] = 0; changed = True
live = [int((w != 0).any(axis=1).sum()) for w in W[:-1]]
UNS = bool(int(net["unsw"])) if "unsw" in net else False  # unsigned inputs
rng = np.random.default_rng(0)
xs = rng.integers(0 if UNS else -(2 ** (ib - 1)), 2**ib if UNS else 2 ** (ib - 1), size=(4000, W[0].shape[1]))
orig = [net[f"w{i}"].astype(np.int64) for i in range(L)], [net[f"b{i}"].astype(np.int64) for i in range(L)]
assert np.array_equal(forward(xs), forward(xs, *orig)), "folding the constant neurons changed the network"
ref = forward(xs)
info = dict(net=args[0], mode=mode, nonzeros=[int((w != 0).sum()) for w in W], live_neurons=live)
out.mkdir(parents=True, exist_ok=True)
obits = max(int(np.abs(B[-1]).max() + (np.abs(W[-1]) * AMAX).sum(axis=1).max()).bit_length() + 1, 2)

if mode == "da":
    sys.path.insert(0, "/mnt/data6/prj/finn_cli_fork/src")
    from finn.custom_op.fpgadataflow.rtl import da_codegen as dc
    ak = dc._import_alkaid()
    n_in = W[0].shape[1]
    inp = ak["FVArray"].from_kif(np.full(n_in, 0 if UNS else 1), np.full(n_in, ib if UNS else ib - 1), np.zeros(n_in, int), ak["HWConfig"](1, 1, -1), 0.0,
                                 {"hard_dc": 2, "search_all_decompose_dc": True})
    x = inp.quantize(k=np.full(n_in, 0 if UNS else 1), i=np.full(n_in, ib if UNS else ib - 1), f=-IT) if IT.any() else inp
    rows = [int(r) for r in opt("--rows", "").split(",") if r]  # layers solved one output at a time
    for i in range(L):
        if i in rows:
            x = np.concatenate([x @ W[i].T[:, j:j + 1].astype(np.float32) for j in range(W[i].shape[0])])
        else:
            x = x @ W[i].T.astype(np.float32)
        if i < L - 1:
            x = x + (B[i] + (1 << (S[i] + TR[i] - 1))).astype(np.float64)
            n_out = len(TR[i])
            x = (x * 2.0 ** -S[i]).quantize(k=np.zeros(n_out, int), i=np.full(n_out, ab), f=-TR[i], overflow_mode="SAT", round_mode="TRN")
        else:
            x = x + B[i].astype(np.float64)
    comb = ak["trace"](inp, x)
    comb = ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](comb)), _skip_op8_cost=True)
    got = np.asarray(comb.predict(xs.astype(np.float64)), dtype=np.float64).reshape(ref.shape)
    info.update(matches_numpy=bool(np.array_equal(got, ref)), cost=float(comb.cost), depth=float(comb.latency[1]), ops=len(comb.ops), rows=rows)
    if "--cost" not in args:
        kw = dict(n_stages=int(opt("--stages"))) if "--stages" in args else dict(latency_cutoff=float(opt("--cutoff", "6.0")))
        fsm = ak["to_pipeline"](comb, verbose=False, **kw)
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
        iw, ow = int(fsm.inp_signals[0].size) * int(sum(ip)), int(fsm.out_signals[0].size) * int(sum(op))
        info.update(stages=len(fsm.logic), latency_cycles=int(fsm.out_signals[0].schedule.bias), in_bits=iw, out_bits=ow, out_slot=int(sum(op)), in_slot=int(sum(ip)))
        (out / "top.sv").write_text(f"""module top(input logic clk, input logic [{iw - 1}:0] din, output logic [{ow - 1}:0] dout);
	fused_wrapper core(.clk(clk), .model_inp(din), .model_out(dout));
endmodule : top
""")
        (out / "files.txt").write_text("\n".join(str((out / f"{n}.v").resolve()) for n in sorted(codes)) + f"\n{(out / 'top.sv').resolve()}\n")
else:
    regs = [int(r) for r in opt("--regs", ",".join(str(i) for i in range(L))).split(",")]
    lines = []
    if UNS:
        cur = [(f"$signed({{1'b0, xr[{i * ib} +: {ib}]}})", 0, 2**ib - 1) for i in range(W[0].shape[1])]
    else:
        cur = [(f"$signed(xr[{i * ib} +: {ib}])", -(2 ** (ib - 1)), 2 ** (ib - 1) - 1) for i in range(W[0].shape[1])]
    for i in range(L):
        nxt = []
        for j in range(W[i].shape[0]):
            rnd = (1 << (S[i] - 1)) if (i < L - 1 and S[i] > 0) else 0
            const = int(B[i][j]) + rnd
            terms, lo, hi = [], const, const
            for c in np.nonzero(W[i][j])[0]:
                w = int(W[i][j, c]); e, l, h = cur[c]
                terms.append((" - " if w < 0 else " + ") + (e if abs(w) == 1 else f"{abs(w)} * {e}"))
                lo, hi = lo + min(w * l, w * h), hi + max(w * l, w * h)
            if i < L - 1 and not terms:
                nxt.append(("0", 0, 0)); continue  # unused neuron
            bits = max(int(lo).bit_length() if lo >= 0 else int(-lo - 1).bit_length(), int(hi).bit_length()) + 1
            lines.append(f"\tuwire signed [{bits - 1}:0]  s{i}_{j} = {bits}'sd0{' - ' if const < 0 else ' + '}{abs(const)}{''.join(terms)};")
            if i < L - 1:
                s = S[i]
                top = f"(s{i}_{j} >>> {s})"
                expr = f"s{i}_{j}[{bits - 1}] ? {ab}'d0 : ({top} > {AMAX}) ? {ab}'d{AMAX} : {ab}'({top})"
                kind = "logic" if i in regs else "uwire"
                lines.append(f"\t{kind} [{ab - 1}:0]  a{i}_{j};")
                lines.append(f"\talways_ff @(posedge clk)  a{i}_{j} <= {expr};" if i in regs else f"\tassign  a{i}_{j} = {expr};")
                nxt.append((f"$signed({{1'b0, a{i}_{j}}})", 0, AMAX))
            else:
                lines.append(f"\talways_ff @(posedge clk)  dout[{j * obits} +: {obits}] <= {obits}'(s{i}_{j});")
        cur = nxt
    iw, ow = W[0].shape[1] * ib, W[-1].shape[0] * obits
    body = "\n".join(lines)
    (out / "top.sv").write_text(f"""module top(input logic clk, input logic [{iw - 1}:0] din, output logic [{ow - 1}:0] dout);
	logic [{iw - 1}:0]  xr;
	always_ff @(posedge clk)  xr <= din;
{body}
endmodule : top
""")
    (out / "files.txt").write_text(f"{(out / 'top.sv').resolve()}\n")
    info.update(regs=regs, latency_cycles=1 + len([r for r in regs if r < L - 1]) + 1, in_bits=iw, out_bits=ow, out_slot=obits, in_slot=ib)
(out / "info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
