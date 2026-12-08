# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Group the children of finn_design_i in a hierarchical utilisation report (hier.tcl) by node type:
LUT, FF, BRAM18 (RAMB36 x 2 + RAMB18), DSP per group.  usage: python hier_groups.py A.rpt [B.rpt ...]"""
import re
import sys
from collections import defaultdict

GROUPS = [("matrix (MVAU)", r"MVAU|MatrixVectorActivation"), ("depthwise (VVAU)", r"VVAU|VectorVectorActivation"),
          ("sliding window", r"ConvolutionInputGenerator"), ("thresholds", r"Thresholding"),
          ("FIFO", r"StreamingFIFO"), ("width converter", r"StreamingDataWidthConverter|DataWidthConverter"),
          ("other", r".")]


def parse(path):
    g = defaultdict(lambda: [0, 0, 0, 0])
    total = None
    for line in open(path):
        m = re.match(r"\|(\s*)(\S+)\s*\|\s*(\S+)\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*(\d+)\s*\|", line)
        if not m:
            continue
        depth = len(m.group(1)) // 2
        inst, lut, ff, b36, b18, dsp = m.group(2), *(int(m.group(i)) for i in range(4, 9))
        row = [lut, ff, 2 * b36 + b18, dsp]
        if inst == "finn_design_i":
            total = row
        elif depth == 2:
            name = next(n for n, rx in GROUPS if re.search(rx, inst))
            g[name] = [a + b for a, b in zip(g[name], row)]
    return total, g


for p in sys.argv[1:]:
    total, g = parse(p)
    print(f"== {p}: total LUT {total[0]:,} FF {total[1]:,} BRAM18 {total[2]:,} DSP {total[3]:,}")
    for n, _ in GROUPS:
        v = g.get(n, [0, 0, 0, 0])
        print(f"   {n:16s} LUT {v[0]:>7,} ({v[0] / total[0] * 100:4.1f}%)  FF {v[1]:>7,}  BRAM18 {v[2]:>5,}  DSP {v[3]:>4,}")
