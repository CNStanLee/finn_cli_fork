# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""How many weights and multiplications does a network with pruned input channels really have? (2026-12-22)  A filter whose output channel no later layer reads
can go as well, so the count of the masks alone is too high for whole channels.  Liveness of channels backwards through the graph: a convolution reads the
input channels with a nonzero weight in a filter that is alive, every other node passes the channels on, the classifier reads all.
usage: effective.py MODEL.onnx...   (import: effective(model) -> (weights kept, weights, multiplications kept, multiplications), hidden convolutions only)"""
import sys
import numpy as np, onnx
from onnx import numpy_helper as nh, shape_inference

V = {64: 1024, 128: 256, 256: 64, 512: 16}  # output pixels of a 32 x 32 image by the output channels of a layer


def liveness(model, init=None):
    init = init or {t.name: nh.to_array(t) for t in model.graph.initializer}
    quant = {x.output[0]: x.input[0] for x in model.graph.node if x.op_type == "Quant" and x.input[0] in init}
    live, conv = {}, {}  # tensor -> live channels (bool vector or True for all), weight name -> (live filters, live inputs)
    join = lambda t, s: live.__setitem__(t, s if t not in live else (True if s is True or live[t] is True else live[t] | s))
    for o in model.graph.output: live[o.name] = True
    for n in reversed(model.graph.node):
        out = [live[o] for o in n.output if o in live]
        if not out: continue
        L = out[0]
        if n.op_type == "Conv":
            k = quant.get(n.input[1], n.input[1]); w = init[k]; f = np.ones(w.shape[0], bool) if L is True else L
            i = (w[f] != 0).any(axis=(0, 2, 3)) if f.any() else np.zeros(w.shape[1], bool); conv[k] = (f, i); join(n.input[0], i)
        elif n.op_type in ("Gemm", "MatMul", "Flatten", "Reshape"):
            for t in n.input:
                if t not in init: join(t, True)
        else:  # activation, normalisation, pooling, addition: channel by channel
            for t in n.input:
                if t and t not in init and t not in quant: join(t, L)
    return init, conv


def effective(model, init=None, detail=False):
    init, conv = liveness(model, init); k = t = mk = mt = 0; rows = {}
    for name, (f, i) in conv.items():
        w = init[name]
        if w.shape[1] == 3: continue
        e = int((w[f] != 0).sum()); v = V[w.shape[0]]; k += e; t += w.size; mk += e * v; mt += w.size * v; r = rows.setdefault(w.shape[0], [0, 0, []]); r[0] += e; r[1] += w.size; r[2].append(f"{f.sum()}x{i.sum()}")
    return (k, t, mk, mt, rows) if detail else (k, t, mk, mt)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        m = onnx.load(p); k, t, mk, mt, rows = effective(m, detail=True); nz = {x.name: nh.to_array(x) for x in m.graph.initializer}
        n = sum((w != 0).sum() for w in nz.values() if w.ndim == 4 and w.shape[1] != 3)
        print(f"{p.split('/')[-1]:32s} nonzero {100 * n / t:5.1f}%  effective weights {100 * k / t:5.1f}%  multiplications {100 * mk / mt:5.1f}%", {h: (round(100 * r[0] / r[1], 1), " ".join(r[2])) for h, r in sorted(rows.items())})
