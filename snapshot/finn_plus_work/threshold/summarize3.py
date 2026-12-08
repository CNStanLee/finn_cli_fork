"""Thresholds by throughput class over all matrix sizes of the sweep.

usage: [OUTDIR=out] summarize3.py <impl> <pattern> [--sizes]
For every bit width and class of dense folding (cycles per input vector): the range over
the matrix sizes of the lowest sparsity from which on
  S / S20   the sparse core is estimated cheaper / at least 20 % cheaper than the dense layer
  D / D20   the unrolled DA core is, with the bits of its streams
A DA threshold marked <= is the lowest sparsity the solver was run for.
"""
import os
import sys
import json
import glob
from collections import defaultdict

impl, pattern = sys.argv[1:3]
per_size = "--sizes" in sys.argv
MARGIN = 0.2
CLASSES = ((0, 32, "<=32"), (33, 64, "64"), (65, 256, "128-256"), (257, 4096, "1k-4k"), (4097, 10**9, ">=16k"))
points = defaultdict(list)
for path in glob.glob(f"{os.environ.get('OUTDIR', 'out')}/*_{impl}_{pattern}.jsonl"):
    for line in open(path):
        p = json.loads(line)
        points[(p["wbits"], p["mw"], p["mh"], p["dense"]["pe"], p["dense"]["simd"])].append(p)


def da_total(r):
    da = r["da"]
    return da["eq"] + da["streams"] if da and "eq" in da else None


def da_saving(r):
    t = da_total(r)
    return None if t is None else 1 - t / (r["dense"]["eq"] + r["dense"]["streams"])


def sp_saving(r):
    s = r["sparse_free"]
    return None if s is None else 1 - s["eq"] / r["dense"]["eq"]


def threshold(rows, saving, margin):
    """Lowest sparsity from which on the saving exceeds the margin; (value, censored)."""
    out, censored = None, False
    for r in sorted(rows, key=lambda r: -r["sparsity"]):
        v = saving(r)
        if v is None:
            censored = out is not None
            break
        if not (v > margin if margin == 0 else v >= margin):
            break
        out = r["sparsity"]
    return out, censored


def show(values):
    """Range of thresholds; 100 stands for 'not up to 99 %'."""
    nums = [100 if v is None else round(100 * v, 1) for v, _ in values]
    cens = any(c for _, c in values)
    lo, hi = min(nums), max(nums)
    text = f"{lo:g}" if lo == hi else f"{lo:g}-{hi:g}"
    text = text.replace("100", "never")
    return ("<=" if cens else "") + text


table = defaultdict(lambda: defaultdict(list))
for (wbits, mw, mh, pe, simd), rows in points.items():
    cycles = rows[0]["dense"]["cycles"]
    cls = next(name for lo, hi, name in CLASSES if lo <= cycles <= hi)
    entry = {
        "size": f"{mw}x{mh}", "cycles": cycles,
        "S": threshold(rows, sp_saving, 0), "S20": threshold(rows, sp_saving, MARGIN),
        "D": threshold(rows, da_saving, 0), "D20": threshold(rows, da_saving, MARGIN),
    }
    table[wbits][cls].append(entry)

for wbits in sorted(table):
    op = next(r[0]["dense"]["op"] for k, r in points.items() if k[0] == wbits)
    sizes = sorted({e["size"] for c in table[wbits].values() for e in c}, key=lambda s: eval(s.replace("x", "*")))
    print(f"\nW{wbits}A{wbits}, dense = {op}, sizes {', '.join(sizes)}")
    print(f"  {'dense cycles/vector':20s} {'S':>10s} {'S20':>10s} {'D':>12s} {'D20':>12s}")
    for _, _, name in CLASSES:
        entries = table[wbits].get(name)
        if not entries:
            continue
        print(
            f"  {name:20s} {show([e['S'] for e in entries]):>10s} {show([e['S20'] for e in entries]):>10s}"
            f" {show([e['D'] for e in entries]):>12s} {show([e['D20'] for e in entries]):>12s}"
        )
        if per_size:
            for e in sorted(entries, key=lambda e: (eval(e["size"].replace("x", "*")), e["cycles"])):
                print(
                    f"      {e['size']:>10s} @{e['cycles']:<6d} {show([e['S']]):>6s} {show([e['S20']]):>10s}"
                    f" {show([e['D']]):>12s} {show([e['D20']]):>12s}"
                )
