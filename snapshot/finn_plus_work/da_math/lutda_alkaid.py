"""B, costed by alkaid itself: shared partial-sum tables for a layer with one-bit inputs.

alkaid 0.8.1 already tabulates one-bit inputs (solver option ``binary_lut``, on by default):
for every output it sorts its active one-bit inputs and puts each full run of 6 into a table
of its own. Here the inputs are cut into groups once for all outputs, so that outputs with
the same weights on a group (up to the sign) read the same table, and the tables are built
with alkaid's own LookupTable, so both sides go through the same cost model.

Variants: alkaid without tables (binary_lut off), alkaid as it is, shared tables over
consecutive inputs and over inputs grouped by how many outputs they share.

usage: lutda_alkaid.py MODEL_int.onnx [LAYER]   (the layer must have one-bit/bipolar inputs)
"""
import json
import sys
import time

import numpy as np

from exact_simplify import load
from finn.custom_op.fpgadataflow.rtl import da_codegen as dc

ak = dc._import_alkaid()
from alkaid.trace.fixed_variable import LookupTable  # noqa: E402

BASE = {"hard_dc": 2, "search_all_decompose_dc": True}


def solve(w, build, opts):
    mw = w.shape[0]
    inp = ak["FVArray"].from_kif(np.zeros(mw, int), np.ones(mw, int), np.zeros(mw, int), ak["HWConfig"](1, 1, -1), 0.0, opts)
    t0 = time.time()
    out = build(inp)
    comb = ak["trace"](inp, out)
    comb = ak["add_surrogate"](ak["dead_code_elimin"](ak["fuse_ternary_adders"](comb)), _skip_op8_cost=True)
    x = np.random.default_rng(0).integers(0, 2, (2000, mw)).astype(np.float64)
    ok = bool(np.array_equal(np.asarray(comb.predict(x), dtype=np.float64).reshape(2000, -1), x @ w))
    n_lut = sum(op.opcode == 8 for op in comb.ops)
    return dict(cost=round(float(comb.cost), 1), tables=int(n_lut), exact=ok, depth=round(float(comb.latency[1]), 2),
                seconds=round(time.time() - t0, 1))


def consecutive(mw, g):
    return [list(range(s, min(s + g, mw))) for s in range(0, mw, g)]


def by_overlap(w, g):
    """Greedy: start a group at the input used by most outputs, add the inputs whose
    (output, sign) pattern overlaps most with the group's."""
    nz = (w != 0)
    left = set(np.flatnonzero(nz.any(axis=1)))
    groups = []
    while left:
        start = max(left, key=lambda i: nz[i].sum())
        grp = [start]
        left.remove(start)
        while len(grp) < g and left:
            cover = nz[grp].sum(axis=0)
            best = max(left, key=lambda i: (cover * nz[i]).sum())
            grp.append(best)
            left.remove(best)
        groups.append(grp)
    return groups


def shared_tables(w, groups):
    mh = w.shape[1]

    def build(inp):
        sig, cols = [], []
        singles = {}
        for idx in groups:
            tables = {}
            for j in range(mh):
                v = w[idx, j]
                nzv = np.flatnonzero(v)
                if len(nzv) == 0:
                    continue
                if len(nzv) == 1:
                    singles.setdefault(idx[nzv[0]], np.zeros(mh))[j] += v[nzv[0]]
                    continue
                s = 1.0 if v[nzv[0]] > 0 else -1.0
                key = tuple(s * v)
                if key not in tables:
                    used = [k for k, val in enumerate(key) if val != 0]
                    tables[key] = (used, np.zeros(mh))
                tables[key][1][j] += s
            for key, (used, col) in tables.items():
                # address over the inputs this table uses; the table holds the partial sums
                address = None
                for pos, k in enumerate(used):
                    term = inp[idx[k]] * float(2**pos)
                    address = term if address is None else address + term
                codes = np.arange(2 ** len(used))[:, None]
                table = ((codes & (2 ** np.arange(len(used)))) != 0) @ np.asarray(key)[used]
                sig.append(address.lookup(table.astype(np.float64), (0.0, float(2 ** len(used) - 1), 1.0)))
                cols.append(col)
        for i, col in singles.items():
            sig.append(inp[i])
            cols.append(col)
        S = ak["FVArray"](np.array(sig, dtype=object), inp.solver_options)
        return S @ np.stack(cols).astype(np.float32)

    return build


def main():
    idt, layers = load(sys.argv[1])
    li = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    w = layers[2 * li][1]
    mw, mh = w.shape
    rows = {}
    rows["alkaid, no tables"] = solve(w, lambda x: x @ w.astype(np.float32), {**BASE, "binary_lut": False})
    rows["alkaid as it is (tables of 6 per output)"] = solve(w, lambda x: x @ w.astype(np.float32), BASE)
    for g in (4, 5, 6):
        rows[f"shared tables, consecutive inputs, {g}"] = solve(w, shared_tables(w, consecutive(mw, g)), BASE)
        rows[f"shared tables, inputs grouped by overlap, {g}"] = solve(w, shared_tables(w, by_overlap(w, g)), BASE)
    base = rows["alkaid as it is (tables of 6 per output)"]["cost"]
    for k, r in rows.items():
        r["vs_alkaid"] = round(r["cost"] / base, 3)
        print(f"{k:48s} {json.dumps(r)}", flush=True)
    out = f"out/lutda_alkaid_{sys.argv[1].split('/')[-1].replace('_int.onnx', '')}_L{li}.json"
    with open(out, "w") as fh:
        json.dump(dict(model=sys.argv[1], layer=li, shape=[mw, mh], nonzero=int(np.count_nonzero(w)), rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
