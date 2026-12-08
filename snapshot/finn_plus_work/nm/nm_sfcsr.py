"""N:M sparsity on the existing folded sparse core (SF-CSR), by the estimates of the flow.

Three masks of the same sparsity are compared for every N:M:
  random  unstructured, the smallest magnitudes of the whole matrix pruned
  adj     N of every M consecutive inputs of a row kept (the usual N:M)
  lane    N of every M kept along the input words of a lane: the inputs c, c+S, c+2S, ...
          for the largest SIMD S, so that every slot of the core gets the same number of
          weights for S and for every SIMD that divides it
and for the lane mask additionally the index of a weight shortened to its place within its
group (the groups are counted by one counter for all slots).

usage: nm_sfcsr.py MW MH WBITS [--impl auto|hls]
One JSON line per point.
"""
import sys
import json
import math
import numpy as np
from qonnx.custom_op.registry import getCustomOp

from common import PART, WWIDTH_MAX, arg, make_layer, resources
from finn.custom_op.fpgadataflow.matrixvectoractivation import MVAU
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.specialize_layers import SpecializeSparseMVAU
from finn.util.sfcsr import sfcsr_group_beats

NMS = ((2, 4), (1, 4), (2, 8), (1, 8), (2, 16), (1, 16))
BUDGETS = (16, 64, 256, 1024, 4096, 16384)


def quantize(g, mask, wbits):
    qmax = 2 ** (wbits - 1) - 1
    mag = np.abs(g)
    q = np.round(g / mag.max() * qmax)
    q = np.where(q == 0, np.sign(g), q)
    q = (q * mask).astype(np.float32)
    i = np.unravel_index(np.argmax(mag * mask), mag.shape)
    q[i] = qmax * np.sign(g[i])
    return q


def masks(mw, mh, n, m, stride, seed=0):
    """Masks of shape (MW, MH) as FINN stores weights: random, adjacent N:M, lane N:M."""
    g = np.random.default_rng(seed).standard_normal((mw, mh))
    mag = np.abs(g)
    k = round((1 - n / m) * g.size)
    random = mag > np.sort(mag, axis=None)[k - 1]

    def top(groups):
        """Keep the n largest along the last axis."""
        order = np.argsort(-groups, axis=-1)
        keep = np.zeros_like(groups, dtype=bool)
        np.put_along_axis(keep, order[..., :n], True, axis=-1)
        return keep

    # adjacent: inputs (j*m .. j*m+m-1) of an output
    adj = top(mag.T.reshape(mh, mw // m, m)).reshape(mh, mw).T
    # lane: input c = word*stride + lane; groups of m words of a lane
    sf = mw // stride
    lanes = mag.T.reshape(mh, sf // m, m, stride).transpose(0, 1, 3, 2)
    lane = top(lanes).transpose(0, 1, 3, 2).reshape(mh, mw).T
    return g, {"random": random, "adj": adj, "lane": lane}


def bram18(depth, width):
    if width == 1:
        return math.ceil(depth / 16384)
    if width == 2:
        return math.ceil(depth / 8192)
    if width <= 4:
        return math.ceil(depth / 4096) * math.ceil(width / 4)
    if width <= 9:
        return math.ceil(depth / 2048) * math.ceil(width / 9)
    if width <= 18 or depth > 512:
        return math.ceil(depth / 1024) * math.ceil(width / 18)
    return math.ceil(depth / 512) * math.ceil(width / 36)


def best_sparse(model, cycles, short=None):
    """Cheapest sparse folding within the cycles. short = (m, stride): index of a weight
    within its group of m*stride/SIMD input words instead of among all input words."""
    node = model.graph.node[0]
    matrix = model.get_initializer(node.input[1]).T
    rows, cols = matrix.shape
    w = getCustomOp(node).get_input_datatype(1).bitwidth()
    inst = getCustomOp(model.transform(SpecializeSparseMVAU(min_speedup=0)).graph.node[0])
    nonzeros = int(np.count_nonzero(matrix))
    out = None
    for pe in (d for d in range(1, rows + 1) if rows % d == 0):
        for simd in (d for d in range(1, min(cols, max(1, WWIDTH_MAX // w)) + 1) if cols % d == 0):
            slots, sf = pe * simd, cols // simd
            if max(sf, rows // pe, -(-nonzeros // slots)) > cycles:
                continue
            if short and short[1] % simd:
                continue  # the lane mask is balanced for the SIMDs that divide its stride
            plain = int(sfcsr_group_beats(matrix, pe, simd).sum())
            regrouped = int(sfcsr_group_beats(matrix, pe, simd, True).sum())
            beats, regroup = min(plain, regrouped), int(regrouped < plain)
            if max(sf, beats) > cycles:
                continue
            inst.set_nodeattr("PE", pe)
            inst.set_nodeattr("SIMD", simd)
            inst.set_nodeattr("sfcsr_regroup", regroup)
            inst.set_nodeattr("sfcsr_beats", beats)
            inst.set_nodeattr("sfcsr_folding", [pe, simd] + [1] * regroup)
            r = resources(inst)
            idx = max(1, (sf - 1).bit_length())
            lut, bram = r["lut"], r["bram"]
            if short:
                group_words = short[0] * short[1] // simd
                idx = max(1, (group_words - 1).bit_length())
                bram = bram - MVAU.bram_estimation(inst, PART) + bram18(beats, slots * (w + idx) + 1)
            cand = dict(eq=lut + 288 * bram, lut=lut, bram=bram, pe=pe, simd=simd, beats=beats,
                        fill=nonzeros / (slots * beats), idx=idx, regroup=regroup,
                        mem_kbit=beats * (slots * (w + idx) + 1) / 1000)
            if out is None or (cand["eq"], slots) < (out["eq"], out["pe"] * out["simd"]):
                out = cand
    return out


mw, mh, wbits = (int(a) for a in sys.argv[1:4])
impl = arg("--impl", "auto")
stride = max(d for d in range(1, WWIDTH_MAX // wbits + 1) if mw % d == 0)
for n, m in NMS:
    if (mw // stride) % m or mw % m:
        continue
    g, all_masks = masks(mw, mh, n, m, stride)
    for name, mask in all_masks.items():
        weights = quantize(g, mask, wbits)
        base = make_layer(weights, wbits, impl)
        seen = set()
        for budget in BUDGETS:
            model = base.transform(SetFolding(budget, mvau_wwidth_max=WWIDTH_MAX))
            inst = getCustomOp(model.graph.node[0])
            fold = (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD"))
            if fold in seen:
                continue
            seen.add(fold)
            dense = resources(inst)
            cycles = int(inst.calc_wmem())
            if cycles <= 1:
                continue
            point = dict(mw=mw, mh=mh, wbits=wbits, impl=impl, n=n, m=m, mask=name, stride=stride,
                         nonzeros=int(np.count_nonzero(weights)), cycles=cycles,
                         dense=dict(dense, pe=fold[0], simd=fold[1], op=model.graph.node[0].op_type),
                         sparse=best_sparse(model, cycles))
            if name == "lane":
                point["sparse_short"] = best_sparse(model, cycles, short=(m, stride))
            print(json.dumps(point), flush=True)
