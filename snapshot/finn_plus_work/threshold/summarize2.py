"""Compact threshold table of the sweep.

usage: summarize2.py <impl> <pattern> [wbits...]
For every bit width and matrix: one line per dense folding with the lowest sparsity of the
grid from which on (for all higher sparsities too)
  S     the flow switches to the folded sparse core (as decided today)
  S20   the folded sparse core is estimated at least 20 % cheaper than the dense layer
  D     the unrolled DA core is estimated cheaper than the dense layer (with stream bits)
  D20   ... at least 20 % cheaper
and what is cheapest at 80 / 90 / 95 % with its saving.
"""
import os
import sys
import json
import glob
from collections import defaultdict

impl, pattern = sys.argv[1:3]
only = [int(a) for a in sys.argv[3:]]
MARGIN = 0.2
points = defaultdict(list)
for path in glob.glob(f"{os.environ.get('OUTDIR', 'out')}/*_{impl}_{pattern}.jsonl"):
    for line in open(path):
        p = json.loads(line)
        points[(p["wbits"], p["mw"] * p["mh"], p["mw"], p["mh"])].append(p)


def threshold(rows, wins):
    out = None
    for r in sorted(rows, key=lambda r: -r["sparsity"]):
        if not wins(r):
            break
        out = r["sparsity"]
    return out


def da_total(r):
    da = r["da"]
    return da["eq"] + da["streams"] if da and "eq" in da else None


def dense_total(r):
    return r["dense"]["eq"] + r["dense"]["streams"]


def da_saving(r):
    return None if da_total(r) is None else 1 - da_total(r) / dense_total(r)


def sp_saving(r):
    s = r["sparse_free"]
    return None if s is None else 1 - s["eq"] / r["dense"]["eq"]


def fmt(t):
    return "  - " if t is None else f"{100 * t:4.3g}".rjust(4)


def best(r):
    if r is None:
        return "   ?     "
    a, b = sp_saving(r), da_saving(r)
    cands = [(v, n) for v, n in ((a, "S"), (b, "D")) if v is not None and v > 0]
    if not cands:
        return "dense    "
    v, n = max(cands)
    return f"{n} {v:+5.0%}  "


for key in sorted(points):
    wbits, _, mw, mh = key
    if only and wbits not in only:
        continue
    by_fold = defaultdict(list)
    for p in points[key]:
        by_fold[(p["dense"]["pe"], p["dense"]["simd"])].append(p)
    op = points[key][0]["dense"]["op"]
    print(f"\nW{wbits}A{wbits}  {mw}x{mh}  ({op})")
    print("   cyc/vec  densePExSIMD |   S   S20 |   D   D20 | best at 80%  90%        95%       | DA solved down to")
    for (pe, simd), rows in sorted(by_fold.items(), key=lambda kv: kv[1][0]["dense"]["cycles"]):
        d = rows[0]["dense"]
        at = {r["sparsity"]: r for r in rows}
        solved = min((r["sparsity"] for r in rows if da_total(r) is not None), default=None)
        print(
            f"  {d['cycles']:8d}  {pe:5d}x{simd:<3d}    |"
            f" {fmt(threshold(rows, lambda r: r['sparse_now'] is not None))}  "
            f"{fmt(threshold(rows, lambda r: (sp_saving(r) or 0) >= MARGIN))} |"
            f" {fmt(threshold(rows, lambda r: (da_saving(r) or -1) > 0))}  "
            f"{fmt(threshold(rows, lambda r: (da_saving(r) or -1) >= MARGIN))} |"
            f" {best(at.get(0.8))} {best(at.get(0.9))} {best(at.get(0.95))} | {fmt(solved)}"
        )
