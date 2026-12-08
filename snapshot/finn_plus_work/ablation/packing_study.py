"""How well do different ways of packing nonzero weights into slot-beats use the slots?

For a weight matrix (rows = outputs) and a folding (PE, SIMD), a beat offers PE x SIMD slots.
  S0 lane      current SF-CSR: slot (row, lane) takes the nonzeros of its row in its lane
  S1p lane+regroup  S0, but a row may be processed with another group at its position
  S1 lane+sort S0 with the rows sorted into groups (needs an output permutation)
  S2 row       a slot takes any nonzero of its row (index over all MW inputs, lane mux)
  S3 row+sort  S2 with the rows sorted into groups
  S4 group     a slot takes any nonzero of its row group (needs output routing)
For each scheme: the folding with the fewest slots within a cycle budget, its beats, the share
of slot-beats that hold a weight (fill) and the weight memory against the dense one.
usage: packing_study.py <model.onnx>... [--min-zero 0.5]
"""
import sys
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def bits(n):
    return max(1, int(n - 1).bit_length())


def beats_of(matrix, pe, simd, scheme):
    """Return the total beats per input vector and the index bits per weight."""
    rows, cols = matrix.shape
    nz = matrix != 0
    sf = cols // simd
    if scheme in ("S0", "S1", "S1p"):
        # nonzeros per (row, lane): column c is lane c % simd of word c // simd
        per_lane = nz.reshape(rows, sf, simd).sum(axis=1)
        need = per_lane.max(axis=1)
        idx = bits(sf)
    elif scheme in ("S2", "S3"):
        need = -(-nz.sum(axis=1) // simd)
        idx = bits(cols)
    else:  # S4
        need = None
        idx = bits(cols) + bits(pe)
    if scheme == "S4":
        group_nnz = nz.sum(axis=1).reshape(rows // pe, pe).sum(axis=1)
        group = np.maximum(1, -(-group_nnz // (pe * simd)))
    else:
        if scheme in ("S1", "S3"):
            need = np.sort(need)[::-1]
        need = need.reshape(rows // pe, pe)
        if scheme == "S1p":
            # every row keeps its position in its group, but may move to another group:
            # sort the rows of each position by themselves
            need = -np.sort(-need, axis=0)
        group = np.maximum(1, need.max(axis=1))
    return int(group.sum()), idx


def best(matrix, budget, max_simd, wbits, scheme):
    rows, cols = matrix.shape
    nnz = int(np.count_nonzero(matrix))
    out = None
    for pe in divisors(rows):
        for simd in divisors(cols):
            if simd > max_simd:
                continue
            beats, idx = beats_of(matrix, pe, simd, scheme)
            cycles = max(cols // simd, beats)
            if cycles > budget:
                continue
            slots = pe * simd
            mem = beats * (slots * (wbits + idx) + 1)
            cand = (slots, mem, cycles, pe, simd, beats, nnz / (slots * beats) if beats else 0)
            if out is None or cand < out:
                out = cand
    return out


min_zero = 0.5
paths = [a for a in sys.argv[1:] if not a.startswith("--")]
if "--min-zero" in sys.argv:
    min_zero = float(sys.argv[sys.argv.index("--min-zero") + 1])
    paths = [p for p in paths if p != sys.argv[sys.argv.index("--min-zero") + 1]]
for path in paths:
    model = ModelWrapper(path)
    frame = max(model.analysis(exp_cycles_per_layer).values())
    print(f"\n{path.split('/')[-5]}: {frame} cycles per frame")
    for node in model.graph.node:
        if not node.op_type.startswith("MVAU"):
            continue
        inst = getCustomOp(node)
        w = model.get_initializer(node.input[1])
        if w is None or inst.get_nodeattr("binaryXnorMode"):
            continue
        w = w.T
        zeros = float((w == 0).mean())
        if zeros < min_zero:
            continue
        rows, cols = w.shape
        wbits = inst.get_input_datatype(1).bitwidth()
        vectors = int(np.prod(inst.get_nodeattr("numInputVectors")))
        budget = frame // vectors
        pe, simd = inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD")
        dense_mem = rows * cols * wbits
        print(f"  {node.name} {cols}x{rows} w{wbits} zeros={zeros:.2f} budget={budget} cycles/vector | dense: {pe*simd} slots (PE={pe}, SIMD={simd}), {dense_mem/1000:.0f} kbit")
        for scheme, label in (("S0", "lane (current)"), ("S1p", "lane + regrouped rows"), ("S1", "lane + sorted rows"), ("S2", "row"), ("S3", "row + sorted rows"), ("S4", "group")):
            b = best(w, budget, max(1, 36 // wbits), wbits, scheme)
            if b is None:
                print(f"      {label:20s} no folding within the budget")
                continue
            slots, mem, cycles, p, q, beats, fill = b
            print(f"      {label:20s} {slots:4d} slots (PE={p:3d}, SIMD={q:2d}) beats={beats:6d} fill={fill:5.1%} weight memory {mem/1000:7.0f} kbit = {mem/dense_mem:4.2f}x dense")
