"""Summarize the threshold sweep: from which sparsity on a variant beats the dense layer.

usage: summarize.py <files.jsonl>... [--detail]
For every matrix size, bit width and dense folding: the lowest sparsity of the grid from which
on (and for all higher sparsities of the grid) the variant is chosen.
  now   sparse core as the flow decides today (gain >= 2x, not costlier than dense)
  ms1   the same without the 2x requirement (gain >= 1x)
  DA    unrolled adder graph cheaper than the dense layer (LUT equivalents + stream bits)
  DA*   unrolled adder graph cheaper than dense and than the sparse core
"""
import sys
import json
from collections import defaultdict

detail = "--detail" in sys.argv
points = defaultdict(list)
for path in (a for a in sys.argv[1:] if not a.startswith("--")):
    for line in open(path):
        p = json.loads(line)
        key = (p["wbits"], p["impl"], p["pattern"], p["mw"], p["mh"])
        points[key].append(p)


def threshold(rows, wins):
    """Lowest sparsity from which on the variant wins at every sparsity of the grid."""
    out = None
    for r in sorted(rows, key=lambda r: -r["sparsity"]):
        if not wins(r):
            break
        out = r["sparsity"]
    return out


def da_total(r):
    da = r["da"]
    if not da or "eq" not in da:
        return None
    return da["eq"] + da["streams"]


def dense_total(r):
    return r["dense"]["eq"] + r["dense"]["streams"]


def da_beats_dense(r):
    return da_total(r) is not None and da_total(r) < dense_total(r)


def da_beats_all(r):
    if not da_beats_dense(r):
        return False
    s = r["sparse_now"]
    return s is None or da_total(r) < s["eq"] + s["streams"]


def fmt(t):
    return "  -  " if t is None else f"{t:5.1%}".replace(".0%", "%").rjust(5)


def saving(r, key):
    s = r[key]
    return None if s is None else 1 - s["eq"] / r["dense"]["eq"]


for key in sorted(points):
    wbits, impl, pattern, mw, mh = key
    by_fold = defaultdict(list)
    for p in points[key]:
        by_fold[(p["dense"]["pe"], p["dense"]["simd"])].append(p)
    print(f"\nW{wbits}A{wbits} {mw}x{mh} dense={impl} pattern={pattern}")
    print("  dense PExSIMD  cyc/vec  dense(LUT/B18/DSP @0%)   now    ms1    DA     DA*  |"
          " saving at 90%: sparse / DA   at 95%: sparse / DA")
    for (pe, simd), rows in sorted(by_fold.items(), key=lambda kv: kv[1][0]["dense"]["cycles"]):
        d = rows[0]["dense"]
        at = {r["sparsity"]: r for r in rows}

        def sav(s):
            r = at.get(s)
            if r is None:
                return "   -  /   - "
            a = saving(r, "sparse_free")
            b = None if da_total(r) is None else 1 - da_total(r) / dense_total(r)
            return f"{'  -  ' if a is None else format(a, '+5.0%')} / {'  -  ' if b is None else format(b, '+5.0%')}"

        print(
            f"  {pe:5d}x{simd:<3d} {d['cycles']:8d}  {d['lut']:7.0f}/{d['bram']:4.0f}/{d['dsp']:4.0f}"
            f"       {fmt(threshold(rows, lambda r: r['sparse_now'] is not None))}  "
            f"{fmt(threshold(rows, lambda r: r['sparse_ms1'] is not None))}  "
            f"{fmt(threshold(rows, da_beats_dense))}  {fmt(threshold(rows, da_beats_all))}  |"
            f"        {sav(0.9)}        {sav(0.95)}"
        )
        if detail:
            for r in sorted(rows, key=lambda r: r["sparsity"]):
                s, f, da = r["sparse_now"], r["sparse_free"], r["da"]
                line = f"      s={r['sparsity']:.3f} nnz={r['nonzeros']:7d} dense eq={r['dense']['eq']:8.0f}"
                if f:
                    line += (f" | sparse {f['pe']}x{f['simd']} beats={f['beats']} fill={f['fill']:.0%}"
                             f" gain={f['gain']:.2f} eq={f['eq']:.0f} (lut {f['lut']:.0f} b18 {f['bram']:.0f})"
                             f" {'CHOSEN' if s else ''}")
                if da and "eq" in da:
                    line += f" | DA lut={da['lut']:.0f} +streams {da['streams']} solve {da['solve_s']}s"
                print(line)
