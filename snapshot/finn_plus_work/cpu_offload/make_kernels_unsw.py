# copy of make_kernels.py for the UNSW-NB15 networks (2026-12-16)
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU offload experiment (HiPEAC, 2026-12-08): kernels and test vectors for one JSC MLP.

For a network NET (jsc/nets/NET.npz, integer model exported by jsc/train.py) this writes into OUT/NET/:
  dense.h       the integer network as plain C, layer by layer, every weight including the zeros (int8 MACs)
  da/           the fused graph of the network solved by da4ml (alkaid, FINN+'s DA core options, as jsc/gen.py)
                and emitted as C++ by alkaid's HLSModel (Vitis flavour, ap_fixed types)
  vectors.bin   the JSC test inputs as the integer model sees them (int32, n x 16) and the reference outputs of
                the integer network (int32, n x 5), header: n, n_in, n_out
The da4ml graph is checked against numpy on the test inputs before anything is written.

usage: python make_kernels.py NET OUT [--n 20000] [--no-da]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/data6/prj/finn_cli_fork/src")
args = sys.argv[1:]
name, OUT = args[0], Path(args[1])
opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d  # noqa: E731
N = int(opt("--n", "20000"))
J = Path("/mnt/data6/finn_plus_work/jsc")
net = np.load(J / f"nets/{name}.npz")
ib, fi, ab, L = int(net["ib"]), int(net["fi"]), int(net["ab"]), int(net["n"])
W = [net[f"w{i}"].astype(np.int64) for i in range(L)]
B = [net[f"b{i}"].astype(np.int64) for i in range(L)]
S = [int(s) for s in net["shifts"]]
AMAX = 2**ab - 1
IT = net["in_trim"].astype(np.int64) if "in_trim" in net else np.zeros(W[0].shape[1], dtype=np.int64)
TR = [net[f"trim{i}"].astype(np.int64) if f"trim{i}" in net else np.zeros(W[i].shape[0], dtype=np.int64) for i in range(L - 1)]


def act(v, s, t):
    return np.clip((v + (1 << (s + t - 1))) >> (s + t), 0, AMAX >> t) << t


def forward(x):
    v = (x.astype(np.int64) >> IT) << IT
    for i in range(L):
        v = v @ W[i].T + B[i]
        if i < L - 1:
            v = act(v, S[i], TR[i])
    return v


# UNSW-NB15: 593 binary inputs, one output, class = its sign (as jsc/sim.py)
u = np.load("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")["test"][:N]
x = u[:, :-1].astype(np.int64)
y = forward(x)
acc = float(((y[:, 0] > 0) == u[:, -1].astype(np.int64)).mean())
out = OUT / name
out.mkdir(parents=True, exist_ok=True)
with open(out / "vectors.bin", "wb") as f:
    f.write(struct.pack("<iii", len(x), x.shape[1], y.shape[1]))
    f.write(x.astype("<i4").tobytes())
    f.write(y.astype("<i4").tobytes())

# ---------------------------------------------------------------- dense C: every weight, zeros included
lines = [f"// {name}: dense integer network, all {sum(w.size for w in W)} weights ({sum(int((w != 0).sum()) for w in W)} nonzero)",
         "#pragma once", "#include <stdint.h>"]
for i in range(L):
    o, n_ = W[i].shape
    lines.append(f"static const int8_t W{i}[{o}][{n_}] = {{" + ",".join("{" + ",".join(str(int(v)) for v in r) + "}" for r in W[i]) + "};")
    lines.append(f"static const int32_t B{i}[{o}] = {{" + ",".join(str(int(v)) for v in B[i]) + "};")
    if i < L - 1:
        lines.append(f"static const int8_t T{i}[{o}] = {{" + ",".join(str(int(v)) for v in TR[i]) + "};")
lines.append(f"static const int8_t IT[{W[0].shape[1]}] = {{" + ",".join(str(int(v)) for v in IT) + "};")
body = [f"static inline void dense_fn(const int32_t *in, int32_t *out) {{",
        f"  int32_t a0[{W[0].shape[1]}];",
        f"  for (int j = 0; j < {W[0].shape[1]}; j++) a0[j] = (in[j] >> IT[j]) << IT[j];"]
prev = "a0"
for i in range(L):
    o, n_ = W[i].shape
    dst = f"a{i + 1}" if i < L - 1 else "out"
    if i < L - 1:
        body.append(f"  int32_t {dst}[{o}];")
    body.append(f"  for (int r = 0; r < {o}; r++) {{")
    body.append(f"    int32_t s = B{i}[r];")
    body.append(f"    for (int c = 0; c < {n_}; c++) s += (int32_t)W{i}[r][c] * {prev}[c];")
    if i < L - 1:
        body.append(f"    int sh = {S[i]} + T{i}[r];")
        body.append(f"    int32_t q = (s + (1 << (sh - 1))) >> sh; int32_t hi = {AMAX} >> T{i}[r];")
        body.append(f"    {dst}[r] = (q < 0 ? 0 : (q > hi ? hi : q)) << T{i}[r];")
    else:
        body.append(f"    {dst}[r] = s;")
    body.append("  }")
    prev = dst
body.append("}")
(out / "dense.h").write_text("\n".join(lines + body) + "\n")
info = dict(net=name, n=len(x), acc_int_on_n=acc, weights=sum(w.size for w in W), nonzeros=sum(int((w != 0).sum()) for w in W),
            macs_dense=sum(w.size for w in W))

# ---------------------------------------------------------------- da4ml: the fused graph, as jsc/gen.py builds it
if "--no-da" not in args:
    from finn.custom_op.fpgadataflow.rtl import da_codegen as dc
    from alkaid.codegen.hls.hls_model import HLSModel
    ak = dc._import_alkaid()
    UNS = bool(int(net["unsw"])) if "unsw" in net else False
    n_in = W[0].shape[1]
    inp = ak["FVArray"].from_kif(np.full(n_in, 0 if UNS else 1), np.full(n_in, ib if UNS else ib - 1), np.zeros(n_in, int),
                                 ak["HWConfig"](1, 1, -1), 0.0, {"hard_dc": 2, "search_all_decompose_dc": True})
    v = inp.quantize(k=np.full(n_in, 0 if UNS else 1), i=np.full(n_in, ib if UNS else ib - 1), f=-IT) if IT.any() else inp
    for i in range(L):
        v = v @ W[i].T.astype(np.float32)
        if i < L - 1:
            v = v + (B[i] + (1 << (S[i] + TR[i] - 1))).astype(np.float64)
            no = len(TR[i])
            v = (v * 2.0 ** -S[i]).quantize(k=np.zeros(no, int), i=np.full(no, ab), f=-TR[i], overflow_mode="SAT", round_mode="TRN")
        else:
            v = v + B[i].astype(np.float64)
    comb = ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](ak["trace"](inp, v))), _skip_op8_cost=True)
    got = np.asarray(comb.predict(x.astype(np.float64)), dtype=np.float64).reshape(y.shape)
    assert np.array_equal(got, y), "the da4ml graph differs from the integer network"
    ops = [op.opcode for op in comb.ops]
    info.update(da_cost=float(comb.cost), da_ops=len(comb.ops), da_depth=float(comb.latency[1]),
                da_opcodes={str(k): ops.count(k) for k in sorted(set(ops))})
    HLSModel(comb, out / "da", prj_name="jsc_da", flavor="vitis", print_latency=False, namespace="jsc_da").write()
(out / "info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
