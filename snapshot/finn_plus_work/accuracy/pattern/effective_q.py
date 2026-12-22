# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""effective.py for the integer weights (2026-12-22): counts after quantisation, so for every kind of mask what is left when weights that round to zero, filters nobody reads
and inputs nobody uses are left out.  usage: effective_q.py MODEL.onnx..."""
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

from effective import effective

for p in sys.argv[1:]:
    m = onnx.load(p); init = {t.name: nh.to_array(t) for t in m.graph.initializer}; q = dict(init)
    for x in m.graph.node:
        if x.op_type == "Quant" and x.input[0] in init and init[x.input[0]].ndim == 4:
            w = init[x.input[0]]; s, z, b = (init[i] for i in x.input[1:4]); a = {y.name: y for y in x.attribute}; narrow = a["narrow"].i if "narrow" in a else 0; hi = 2 ** (float(b) - 1) - 1
            q[x.input[0]] = np.clip(np.round(w / s + z), -hi if narrow else -hi - 1, hi)
    f = effective(m, init, True); k, t, mk, mt, rows = effective(m, q, True)
    n = sum(int((w != 0).sum()) for w in q.values() if w.ndim == 4 and w.shape[1] != 3); v = {64: 1024, 128: 256, 256: 64, 512: 16}; nm = sum(int((w != 0).sum()) * v[w.shape[0]] for w in q.values() if w.ndim == 4 and w.shape[1] != 3)
    print(f"{p.split('/')[-1]:34s} mask, live only {100 * f[0] / t:5.1f}% weights {100 * f[2] / mt:5.1f}% mults | integer nonzero {100 * n / t:5.1f}% weights {100 * nm / mt:5.1f}% mults | integer nonzero, live only {100 * k / t:5.1f}% weights {100 * mk / mt:5.1f}% mults |", {h: round(100 * r[0] / r[1], 1) for h, r in sorted(rows.items())})
