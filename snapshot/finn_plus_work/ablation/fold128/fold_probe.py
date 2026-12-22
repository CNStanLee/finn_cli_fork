"""2026-12-18: run `finn build` with every folding judged by SpecializeSparseMVAU written to $FOLD_PROBE_OUT (one JSON line per layer):
shape, max cycles per input vector, chosen (PE, SIMD, beats, order) and every candidate [PE, SIMD, beats, order, cost or null].
usage: python3 fold_probe.py <the arguments of finn build>"""
import json
import math
import os
import sys
from importlib.metadata import entry_points

import finn.transformation.fpgadataflow.specialize_layers as sl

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
