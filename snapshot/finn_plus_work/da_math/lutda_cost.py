"""B: hybrid lookup-table / shift-add realization of unrolled MatMul layers (cost model).

da4ml (alkaid) builds a constant matrix product from shift-add adders only. Classical
distributed arithmetic tabulates partial sums instead: the partial sum of a few inputs whose
bits together are at most 6 is a function of at most 6 bits, so every output bit of it is
one LUT6 (two of them share a LUT6 if the function has at most 5 inputs).

The hybrid: the inputs are cut into groups of at most K bits. For every neuron and every
group in which the neuron has two or more nonzero weights, the partial sum over that group
is tabulated (stage 1); a neuron with one nonzero weight in a group takes that input as it
is. Stage 2 is alkaid's shift-add graph over the inputs and the tabulated partial sums, with
the sharing it finds. Identical partial sums (up to the sign) are tabulated once.

Stage 1 is counted in LUTs: the output bits that are not constant and not an input bit; one
LUT6 each, or one per two bits for functions of at most 5 inputs. Stage 2 and the plain
shift-add graph are counted as alkaid's cost (adder result bits, about one LUT each on a
carry chain), so both sides are in the same unit. Calibration against synthesis is
separate (Vivado).

usage: lutda_cost.py MODEL_int.onnx [WEIGHTS.npz] OUT.json
"""
import itertools
import json
import sys
import time

import numpy as np
from qonnx.core.datatype import DataType

from exact_simplify import load
from finn.custom_op.fpgadataflow.rtl import da_codegen as dc


def kif_of(lo: float, hi: float) -> tuple[int, int]:
    """Sign flag and integer bits of the integer range [lo, hi]."""
    lo, hi = int(lo), int(hi)
    if lo < 0:
        return 1, max(int(hi).bit_length(), int(-lo - 1).bit_length())
    return 0, max(int(hi).bit_length(), 1)


def table_luts(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[int, int, int, int]:
    """LUTs of the partial sum v.x over the group (x_i integer in [lo_i, hi_i]); and its
    range and the number of input bits."""
    bits = [int(h - l).bit_length() for l, h in zip(lo, hi)]
    nbits = sum(bits)
    xs = np.array(list(itertools.product(*[range(int(l), int(h) + 1) for l, h in zip(lo, hi)])), dtype=np.int64)
    # the encoded input bits (offset binary), to spot outputs that are an input bit
    enc = []
    for c, (l, b) in enumerate(zip(lo, bits)):
        for k in range(b):
            enc.append(((xs[:, c] - int(l)) >> k) & 1)
    p = xs @ v.astype(np.int64)
    pmin, pmax = int(p.min()), int(p.max())
    k, i = kif_of(pmin, pmax)
    width = k + i
    nontrivial = 0
    for bit in range(width):
        col = (p >> bit) & 1  # two's complement bit (numpy >> is arithmetic)
        if np.all(col == col[0]):
            continue
        if any(np.array_equal(col, e) or np.array_equal(col, 1 - e) for e in enc):
            continue
        nontrivial += 1
    luts = nontrivial if nbits > 5 else (nontrivial + 1) // 2
    return luts, pmin, pmax, nbits


def shift_add_cost(mat: np.ndarray, k: np.ndarray, i: np.ndarray) -> float:
    """alkaid cost of x @ mat for integer inputs of the given sign flags and integer bits."""
    ak = dc._import_alkaid()
    opts = {"hard_dc": 2, "search_all_decompose_dc": True}
    inp = ak["FVArray"].from_kif(k, i, np.zeros(len(k), dtype=int), ak["HWConfig"](1, 1, -1), 0.0, opts)
    out = inp @ mat.astype(np.float32)
    comb = ak["trace"](inp, out)
    comb = ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](comb)), _skip_op8_cost=True)
    return float(comb.cost)


def hybrid(w: np.ndarray, lo: np.ndarray, hi: np.ndarray, gsize: int) -> dict:
    mw, mh = w.shape
    in_k = (lo < 0).astype(int)
    in_i = np.array([kif_of(a, b)[1] for a, b in zip(lo, hi)])
    groups = [list(range(s, min(s + gsize, mw))) for s in range(0, mw, gsize)]
    stage1, tables = 0, {}
    cols = {}  # signal -> column vector over the neurons
    sig_kif = {}
    for g, idx in enumerate(groups):
        for j in range(mh):
            v = w[idx, j]
            nz = np.flatnonzero(v)
            if len(nz) == 0:
                continue
            if len(nz) == 1:
                key = ("x", idx[nz[0]])
                sig_kif[key] = (in_k[idx[nz[0]]], in_i[idx[nz[0]]])
                cols.setdefault(key, np.zeros(mh))[j] += v[nz[0]]
                continue
            sign = 1.0 if v[nz[0]] > 0 else -1.0
            key = ("t", g, tuple(sign * v))
            if key not in tables:
                luts, pmin, pmax, _ = table_luts(sign * v, lo[idx], hi[idx])
                tables[key] = luts
                stage1 += luts
                sig_kif[key] = kif_of(pmin, pmax)
            cols.setdefault(key, np.zeros(mh))[j] += sign
    keys = list(cols)
    mat = np.stack([cols[c] for c in keys])
    k = np.array([sig_kif[c][0] for c in keys])
    i = np.array([sig_kif[c][1] for c in keys])
    stage2 = shift_add_cost(mat, k, i)
    return dict(gsize=gsize, tables=len(tables), stage1_luts=int(stage1), stage2_cost=stage2, total=stage1 + stage2)


def main():
    model = sys.argv[1]
    out = sys.argv[-1]
    idt, layers = load(model)
    if len(sys.argv) > 3:  # weights from the exact simplification
        arrs = np.load(sys.argv[2])
        layers = [[k, arrs[f"arr_{n}"]] for n, (k, _) in enumerate(layers)]
    bipolar = idt.get_canonical_name() == "BIPOLAR"
    mw = layers[0][1].shape[0]
    if bipolar:  # the bits b of x = 2b - 1; the offset goes to the thresholds
        lo, hi = np.zeros(mw), np.ones(mw)
    else:
        lo, hi = np.full(mw, float(idt.min())), np.full(mw, float(idt.max()))
    rows = []
    for li in range(0, len(layers), 2):
        w = layers[li][1]
        t0 = time.time()
        base = shift_add_cost(w, (lo < 0).astype(int), np.array([kif_of(a, b)[1] for a, b in zip(lo, hi)]))
        bits = int(hi[0] - lo[0]).bit_length()
        options = sorted({max(1, 6 // bits), max(1, 5 // bits)})
        res = [hybrid(w, lo, hi, g) for g in options if g > 1]
        best = min(res, key=lambda r: r["total"]) if res else None
        row = dict(layer=li // 2, shape=list(w.shape), input_bits=bits, nonzero=int(np.count_nonzero(w)),
                   shift_add=base, hybrid=res, best=None if best is None else best["total"],
                   ratio=None if best is None else round(best["total"] / base, 3), seconds=round(time.time() - t0, 1))
        rows.append(row)
        print(json.dumps(row), flush=True)
        if li + 1 < len(layers):
            n_thr = layers[li + 1][1].shape[1]
            m = w.shape[1]
            lo, hi = np.zeros(m), np.full(m, float(n_thr))
    tot_base = sum(r["shift_add"] for r in rows)
    tot_best = sum(r["best"] if r["best"] is not None and r["best"] < r["shift_add"] else r["shift_add"] for r in rows)
    summary = dict(model=model, layers=rows, shift_add_total=tot_base, hybrid_total=tot_best, ratio=round(tot_best / tot_base, 3))
    print("matmul total: shift-add", tot_base, "hybrid (per layer the better)", tot_best, f"{tot_best / tot_base - 1:+.1%}", flush=True)
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
