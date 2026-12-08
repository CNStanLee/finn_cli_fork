"""What would relative indices change for the folded sparse core?

SF-CSR stores with every weight the index of its input word (clog2(MW/SIMD) bits). A slot
could store the distance to its previous input word in fewer bits instead, with a weight of
zero as a filler where a distance does not fit. For every sparsity: the cheapest folding as
it is today and with relative indices of the best width, both with regrouped rows.

usage: delta.py MW MH WBITS BUDGET [--impl auto|hls] [--pattern random|dead40]
"""
import sys
import math
import numpy as np
from qonnx.custom_op.registry import getCustomOp

from common import PART, WWIDTH_MAX, arg, make_layer, make_weights, resources
from finn.custom_op.fpgadataflow.matrixvectoractivation import MVAU
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.specialize_layers import SpecializeSparseMVAU

mw, mh, wbits, budget = (int(a) for a in sys.argv[1:5])
impl = arg("--impl", "auto")
pattern = arg("--pattern", "random")
SPARSITIES = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def bram18(depth, width):
    """RAMB18s of a memory, as MVAU.bram_estimation counts them."""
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


def slot_needs(matrix, simd, delta_bits):
    """Entries per (row, lane): its weights and, with relative indices, the fillers."""
    rows, cols = matrix.shape
    sf = cols // simd
    nz = (matrix != 0).reshape(rows, sf, simd)
    if delta_bits is None:
        return nz.sum(axis=1)
    reach = 2**delta_bits - 1
    index = np.arange(sf)[None, :, None]
    last = np.maximum.accumulate(np.where(nz, index, 0), axis=1)
    previous = np.concatenate([np.zeros((rows, 1, simd), dtype=last.dtype), last[:, :-1]], axis=1)
    gap = np.where(nz, index - previous, 0)
    fillers = np.maximum(0, -(-gap // reach) - 1)
    return (nz + fillers * nz).sum(axis=1)


def regrouped_beats(needs, pe):
    """Beats with the rows of every position sorted by the beats they need."""
    rows = needs.shape[0]
    need = needs.max(axis=1).reshape(rows // pe, pe)
    need = -np.sort(-need, axis=0)
    return int(np.maximum(1, need.max(axis=1)).sum())


def best(model, cycles, relative):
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
            idx = max(1, (sf - 1).bit_length())
            for bits in (range(1, idx) if relative else [None]):
                beats = regrouped_beats(slot_needs(matrix, simd, bits), pe)
                if max(sf, beats) > cycles:
                    continue
                inst.set_nodeattr("PE", pe)
                inst.set_nodeattr("SIMD", simd)
                inst.set_nodeattr("sfcsr_regroup", 1)
                inst.set_nodeattr("sfcsr_beats", beats)
                inst.set_nodeattr("sfcsr_folding", [pe, simd, 1])
                r = resources(inst)
                other = r["bram"] - MVAU.bram_estimation(inst, PART)
                width = slots * (w + (bits or idx)) + 1
                # an adder per slot turns the distance into the index of the input word
                lut = r["lut"] + (slots * idx if relative else 0)
                bram = other + bram18(beats, width)
                cand = (lut + 288 * bram, pe, simd, bits or idx, beats, beats * width, lut, bram)
                if out is None or cand < out:
                    out = cand
    return out


print(f"{mw}x{mh} W{wbits} {pattern}, dense folded for {budget} cycles per input vector")
print("  sparsity | dense eq | today: fold idx beats kbit  eq  (x dense) | relative: fold bits beats kbit  eq  (x dense)")
for sparsity in SPARSITIES:
    weights = make_weights(mw, mh, wbits, sparsity, 0, pattern)
    model = make_layer(weights, wbits, impl).transform(SetFolding(budget, mvau_wwidth_max=WWIDTH_MAX))
    inst = getCustomOp(model.graph.node[0])
    dense = resources(inst)
    cycles = int(inst.calc_wmem())
    line = f"  {sparsity:7.1%}  | {dense['eq']:8.0f} |"
    for relative in (False, True):
        c = best(model, cycles, relative)
        if c is None:
            line += "   no folding |"
            continue
        eq, pe, simd, bits, beats, mem = c[:6]
        line += f" {pe:3d}x{simd:<2d} {bits:2d}b {beats:5d} {mem / 1000:6.1f} {eq:7.0f} ({eq / dense['eq']:4.2f}x) |"
    print(line, flush=True)
