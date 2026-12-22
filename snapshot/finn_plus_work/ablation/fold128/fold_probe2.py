"""2026-12-18: like fold_probe.py, but with ram_style "auto" a weight memory up to $FOLD_PROBE_LUTRAM_DEPTH words deep counts as
distributed RAM (what ram_style "distributed" would build), in the folding search and in the estimate reports. Estimate only: the
hardware would need ram_style set on those layers.  usage: python3 fold_probe2.py <the arguments of finn build>"""
import json
import math
import os
import sys
from importlib.metadata import entry_points

import finn.custom_op.fpgadataflow.matrixvectoractivation as mv
import finn.transformation.fpgadataflow.specialize_layers as sl

LIMIT = float(os.environ["FOLD_PROBE_LUTRAM_DEPTH"])
orig_lutram = mv.memstream_in_lutram


def lutram(fpgapart, ram_style, depth, width):
    if ram_style == "auto" and depth <= LIMIT:
        return True
    return orig_lutram(fpgapart, ram_style, depth, width)


mv.memstream_in_lutram = lutram

orig = sl.cheapest_sfcsr_folding
OUT = os.environ["FOLD_PROBE_OUT"]


def probed(matrix, max_cycles, max_simd=None, cost=None, regroup=False, orders=None):
    rec = []

    def judged(*a):
        v = cost(*a)
        rec.append([int(x) for x in a] + [None if v == math.inf else float(v)])
        return v

    r = orig(matrix, max_cycles, max_simd, judged if cost is not None else None, regroup, orders)
    with open(OUT, "a") as f:
        f.write(json.dumps({"shape": list(matrix.shape), "max_cycles": int(max_cycles), "max_simd": max_simd,
                            "result": [int(x) for x in r] if r else None, "candidates": rec}) + "\n")
    return r


sl.cheapest_sfcsr_folding = probed
ep = [e for e in entry_points(group="console_scripts") if e.name == "finn"][0]
sys.argv = ["finn"] + sys.argv[1:]
sys.exit(ep.load()())
