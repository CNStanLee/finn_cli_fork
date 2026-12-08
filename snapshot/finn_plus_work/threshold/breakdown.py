"""Where do the resources of the folded sparse core go near its break-even, and what would
other ways of packing change?

usage: breakdown.py MW MH WBITS BUDGET [--impl auto|hls] [--pattern random|balanced]
For every sparsity: the dense layer, the cheapest sparse folding as it is today, and the
cheapest one if all rows were sorted into row groups (needs an output permutation that the
next layer absorbs). Weight memory bits are split into the weights themselves, their
indices, and the padding of slots without a weight.
"""
import sys
import numpy as np
from qonnx.custom_op.registry import getCustomOp

from common import PART, WWIDTH_MAX, arg, make_layer, make_weights, resources
from finn.custom_op.fpgadataflow.matrixvectoractivation import MVAU
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.specialize_layers import SpecializeSparseMVAU
from finn.util.sfcsr import sfcsr_group_beats

mw, mh, wbits, budget = (int(a) for a in sys.argv[1:5])
impl = arg("--impl", "auto")
pattern = arg("--pattern", "random")
SPARSITIES = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975)


def sorted_beats(matrix, pe, simd):
    """Beats if the rows are sorted by the beats they need and grouped in that order."""
    rows, cols = matrix.shape
    need = (matrix != 0).reshape(rows, cols // simd, simd).sum(axis=1).max(axis=1)
    need = np.sort(need)[::-1].reshape(rows // pe, pe)
    return int(np.maximum(1, need.max(axis=1)).sum())


def candidates(model, cycles, beats_of):
    node = model.graph.node[0]
    dense_inst = getCustomOp(node)
    matrix = model.get_initializer(node.input[1]).T
    rows, cols = matrix.shape
    max_simd = max(1, WWIDTH_MAX // dense_inst.get_input_datatype(1).bitwidth())
    sparse = model.transform(SpecializeSparseMVAU(min_speedup=0))
    inst = getCustomOp(sparse.graph.node[0])
    nonzeros = int(np.count_nonzero(matrix))
    out = []
    for pe in (d for d in range(1, rows + 1) if rows % d == 0):
        for simd in (d for d in range(1, min(cols, max_simd) + 1) if cols % d == 0):
            slots = pe * simd
            if max(cols // simd, rows // pe, -(-nonzeros // slots)) > cycles:
                continue
            beats, regroup = beats_of(matrix, pe, simd)
            if max(cols // simd, beats) > cycles:
                continue
            inst.set_nodeattr("PE", pe)
            inst.set_nodeattr("SIMD", simd)
            inst.set_nodeattr("sfcsr_regroup", regroup)
            inst.set_nodeattr("sfcsr_beats", beats)
            inst.set_nodeattr("sfcsr_folding", [pe, simd] + [1] * regroup)
            r = resources(inst)
            word = inst.get_instream_width(1)
            idx = (word - 1) // slots - wbits_of(inst)
            r.update(
                pe=pe, simd=simd, beats=beats, fill=nonzeros / (slots * beats),
                wmem=beats * word, bits_w=nonzeros * wbits_of(inst), bits_i=nonzeros * idx,
                wmem_bram=MVAU.bram_estimation(inst, PART), idx=idx,
            )
            out.append(r)
    return min(out, key=lambda c: (c["eq"], c["pe"] * c["simd"]), default=None)


def wbits_of(inst):
    return inst.get_input_datatype(1).bitwidth()


def lane(matrix, pe, simd):
    plain = int(sfcsr_group_beats(matrix, pe, simd).sum())
    regrouped = int(sfcsr_group_beats(matrix, pe, simd, True).sum())
    return min(plain, regrouped), int(regrouped < plain)


def full_sort(matrix, pe, simd):
    return sorted_beats(matrix, pe, simd), 1


def show(label, c, dense):
    if c is None:
        print(f"    {label:9s} no folding")
        return
    pad = c["wmem"] - c["bits_w"] - c["bits_i"]
    print(
        f"    {label:9s} {c['pe']:3d}x{c['simd']:<2d} beats={c['beats']:5d} fill={c['fill']:4.0%}"
        f" | LUT {c['lut']:6.0f} B18 {c['bram']:4.0f} (weights {c['wmem_bram']:3.0f})"
        f" eq {c['eq']:7.0f} = {c['eq'] / dense['eq']:4.2f}x dense"
        f" | weight memory {c['wmem'] / 1000:6.1f} kbit = {c['wmem'] / dense['wbits_total']:4.2f}x dense:"
        f" weights {c['bits_w'] / c['wmem']:3.0%}, indices {c['bits_i'] / c['wmem']:3.0%} ({c['idx']} bit),"
        f" padding {pad / c['wmem']:3.0%}"
    )


for sparsity in SPARSITIES:
    weights = make_weights(mw, mh, wbits, sparsity, 0, pattern)
    model = make_layer(weights, wbits, impl).transform(SetFolding(budget, mvau_wwidth_max=WWIDTH_MAX))
    inst = getCustomOp(model.graph.node[0])
    dense = resources(inst)
    dense["wbits_total"] = mw * mh * wbits_of(inst)
    cycles = int(inst.calc_wmem())
    print(
        f"{mw}x{mh} W{wbits} {pattern} sparsity {sparsity:.3f}: dense {inst.get_nodeattr('PE')}x"
        f"{inst.get_nodeattr('SIMD')} {cycles} cycles | LUT {dense['lut']:.0f} B18 {dense['bram']:.0f}"
        f" DSP {dense['dsp']:.0f} eq {dense['eq']:.0f} | weight memory {dense['wbits_total'] / 1000:.1f} kbit"
    )
    show("today", candidates(model, cycles, lane), dense)
    show("row sort", candidates(model, cycles, full_sort), dense)
