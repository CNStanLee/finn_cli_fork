"""X2 stepwise ablation (2026-12-16): the fused network of jsc/gen.py with its optimisations switchable one by one.

Levels of the ladder (L0 = FINN HLS chain, L1 = one adder graph per layer with streams and FIFOs, L2 = L1 without FIFOs
are FINN+ builds, see jsc_chain/ and latency/):
  L3  fused: the layers in one module without streams, activation by comparators, no neuron removed, register after
      every layer
  L4  L3 with the activation as shift and saturation (bit slice)
  L5  L4 without the constant and unused neurons
  L6  L5 with the generator chosen per network: adder graph (= L5) or constant logic left to synthesis (L6s)
  L7  L5 pipelined across the layers (one graph, registers where the clock needs them); L7s: L6s with a register after
      every second layer only

usage: gen_ladder.py NET.npz OUTDIR LEVEL [--cutoff X]      LEVEL in L3 L4 L5 L6s L7 L7s
The output directory has the same format as gen.py's, so jsc/sim.py checks it against the integer network.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

args = sys.argv[1:]
net, out, level = np.load(args[0]), Path(args[1]), args[2]
cutoff = float(args[args.index("--cutoff") + 1]) if "--cutoff" in args else 4.25  # 0.85 per ns at 5 ns
GEN = "/mnt/data6/finn_plus_work/jsc/gen.py"
assert level in ("L3", "L4", "L5", "L6s", "L7", "L7s"), level
assert not any(k.startswith("trim") or k == "in_trim" for k in net.files), "trimmed nets not supported"
L = int(net["n"])
if level in ("L6s", "L7s", "L7"):  # gen.py does these three as it is: slice activation, neurons removed
    extra = {"L6s": ["--mode", "syn"], "L7": ["--mode", "da", "--cutoff", str(cutoff)],
             "L7s": ["--mode", "syn", "--regs", ",".join(str(i) for i in range(L) if i % 2 == 1)]}[level]
    subprocess.run([sys.executable, GEN, args[0], str(out), *extra], check=True)
    info = json.loads((out / "info.json").read_text())
    info["level"] = level
    (out / "info.json").write_text(json.dumps(info, indent=1))
    sys.exit(0)

sys.path.insert(0, "/mnt/data6/prj/finn_cli_fork/src")
from finn.custom_op.fpgadataflow.rtl import da_codegen as dc  # noqa: E402

ak = dc._import_alkaid()
COMPARE, PRUNE = level == "L3", level == "L5"
ib, ab = int(net["ib"]), int(net["ab"])
W = [net[f"w{i}"].astype(np.int64) for i in range(L)]
B = [net[f"b{i}"].astype(np.int64) for i in range(L)]
S = [int(s) for s in net["shifts"]]
AMAX = 2**ab - 1
UNS = bool(int(net["unsw"])) if "unsw" in net else False


def act(v, s):
    return np.clip((v + ((1 << s) >> 1)) >> s, 0, AMAX)


def forward(x, W, B):
    v = x.astype(np.int64)
    for i in range(L):
        v = v @ W[i].T + B[i]
        if i < L - 1:
            v = act(v, S[i])
    return v


rng = np.random.default_rng(0)
xs = rng.integers(0 if UNS else -(2 ** (ib - 1)), 2**ib if UNS else 2 ** (ib - 1), size=(4000, W[0].shape[1]))
ref = forward(xs, W, B)
if PRUNE:  # as in gen.py
    W, B = [w.copy() for w in W], [b.copy() for b in B]
    changed = True
    while changed:
        changed = False
        for i in range(L - 1):
            dead = ~(W[i + 1] != 0).any(axis=0)
            if (W[i][dead] != 0).any():
                W[i][dead] = 0
                changed = True
            const = ~(W[i] != 0).any(axis=1) & (W[i + 1] != 0).any(axis=0)
            if const.any():
                B[i + 1] += W[i + 1][:, const] @ act(B[i][const], S[i])
                W[i + 1][:, const] = 0
                changed = True
    for i in range(L - 1):  # a neuron without inputs is not read any more: its bias is dropped as well
        B[i][~(W[i] != 0).any(axis=1)] = 0
    assert np.array_equal(forward(xs, W, B), ref), "removing neurons changed the network"
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("*.v"):
    old.unlink()


def solve(i):
    """Layer i as one adder graph: matmul, bias and activation."""
    n_in = W[i].shape[1]
    signed = i == 0 and not UNS
    bits = ib if i == 0 else ab
    inp = ak["FVArray"].from_kif(np.full(n_in, int(signed)), np.full(n_in, bits - int(signed)), np.zeros(n_in, int),
                                 ak["HWConfig"](1, 1, -1), 0.0, {"hard_dc": 2, "search_all_decompose_dc": True})
    x = inp @ W[i].T.astype(np.float32)
    n_out = W[i].shape[0]
    if i == L - 1:
        x = x + B[i].astype(np.float64)
    elif COMPARE:
        k = np.arange(1, AMAX + 1)
        thr = (k[None, :] << S[i]) - ((1 << S[i]) >> 1) - B[i][:, None]
        layer = dc.FusedLayer("threshold", thr.astype(np.float64)) if hasattr(dc, "FusedLayer") else None
        if layer is not None:
            x, how = dc._trace_threshold(x, layer, "compare")
            assert how == "compare"
        else:
            reached = [None] + [x >= thr[:, j].astype(np.float64) for j in range(AMAX)]
            count = None
            for b in range(ab):  # thermometer code to binary, as da_codegen._trace_threshold
                bit, m = None, 1
                while m * 2**b <= AMAX:
                    up = (m + 1) * 2**b
                    term = reached[m * 2**b] & ~reached[up] if up <= AMAX else reached[m * 2**b]
                    bit = term if bit is None else bit | term
                    m += 2
                count = bit if count is None else count | (bit * float(2**b))
            x = count
    else:
        x = ((x + (B[i] + ((1 << S[i]) >> 1)).astype(np.float64)) * 2.0 ** -S[i]).quantize(
            k=np.zeros(n_out, int), i=np.full(n_out, ab), f=np.zeros(n_out, int), overflow_mode="SAT", round_mode="TRN")
    comb = ak["trace"](inp, x)
    return ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](comb)), _skip_op8_cost=True)


combs = [solve(i) for i in range(L)]
v = xs.astype(np.float64)
for i, comb in enumerate(combs):
    v = np.asarray(comb.predict(v), dtype=np.float64).reshape(len(xs), W[i].shape[0])
matches = bool(np.array_equal(v, ref))

codes, body, lat, stages, widths = {}, [], 0, 0, {}
prev = None
for i, comb in enumerate(combs):
    fsm = ak["to_pipeline"](comb, verbose=False, latency_cutoff=cutoff)
    name = f"l{i}"
    mods = ak["fsm_logic_gen"](fsm, name, print_latency=False)
    stage_names = [k for k in mods if k != name]  # logic0, logic1, ...: the same names in every layer
    for key, text in mods.items():
        if key == name and i < L - 1:
            # the next layer registers its inputs: without this every layer boundary had two registers in a row
            moved = re.findall(r"^\s*(model_out\[[^\]]*\]) <= ([^;]*);\n", text, re.M)
            assert moved and text.count("output reg ") == 1
            text = re.sub(r"^\s*model_out\[[^\]]*\] <= [^;]*;\n", "", text, flags=re.M).replace("output reg ", "output wire ")
            text = text.replace("    always @(posedge clk)", "".join(f"    assign {a} = {b};\n" for a, b in moved) + "    always @(posedge clk)", 1)
        codes[key if key == name else f"{name}_{key}"] = dc.prefix_module_names(text, f"{name}_", stage_names)
    codes[f"{name}_wrapper"] = ak["generate_io_wrapper"](fsm, name)
    (ki, ii, fi_), (ko, io, fo) = (dc._padded_precision(s[0].precisions) for s in (fsm.inp_signals, fsm.out_signals))
    ni, no, si, so = W[i].shape[1], W[i].shape[0], int(ki + ii + fi_), int(ko + io + fo)
    assert int(fsm.inp_signals[0].size) == ni and int(fsm.out_signals[0].size) == no
    assert fi_ <= 0 and fo <= 0
    if i == 0:
        in_slot, iw = si, si * ni
        assert fi_ == 0
        body.append(f"\twire [{iw - 1}:0] i0 = din;")
    else:  # elements of the layer before (value = field << -f) into the fields of this layer
        p_so, p_fo, p_ko = prev
        assert not p_ko and not ki, "activations are unsigned"
        body.append(f"\twire [{si * ni - 1}:0] i{i};")
        for e in range(ni):
            sh = -p_fo + fi_
            src = f"o{i - 1}[{e * p_so} +: {p_so}]"
            full = f"({{{{{si + abs(sh)}{{1'b0}}}}, {src}}} {'<<' if sh >= 0 else '>>'} {abs(sh)})"
            body.append(f"\tassign i{i}[{e * si} +: {si}] = {si}'({full});")
    body.append(f"\twire [{so * no - 1}:0] o{i};")
    body.append(f"\tl{i}_wrapper u{i}(.clk(clk), .model_inp(i{i}), .model_out(o{i}));")
    prev = (so, fo, ko)
    lat += int(fsm.out_signals[0].schedule.bias) - (1 if i < L - 1 else 0)
    stages += len(fsm.logic)
assert fo == 0
ow, out_slot = so * no, so
src = Path(dc._primitive_source_dir())
text = "\n".join(codes.values())
for prim in dc.DA_PRIMITIVE_MODULES:
    if re.search(rf"(?<![\w$]){prim}\s*#\s*\(", text):
        codes[prim] = (src / f"{prim}.v").read_text()
for name, code in codes.items():
    (out / f"{name}.v").write_text(code)
nl = "\n"
(out / "top.sv").write_text(f"""module top(input logic clk, input logic [{iw - 1}:0] din, output logic [{ow - 1}:0] dout);
{nl.join(body)}
	assign dout = o{L - 1};
endmodule : top
""")
(out / "files.txt").write_text(nl.join(str((out / f"{n}.v").resolve()) for n in sorted(codes)) + f"{nl}{(out / 'top.sv').resolve()}{nl}")
info = dict(net=args[0], level=level, mode="da", matches_numpy=matches, nonzeros=[int((w != 0).sum()) for w in W],
            cost=sum(float(c.cost) for c in combs), cost_layers=[float(c.cost) for c in combs], ops=sum(len(c.ops) for c in combs),
            stages=stages, latency_cycles=lat, in_bits=iw, out_bits=ow, in_slot=in_slot, out_slot=out_slot, cutoff=cutoff)
(out / "info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
