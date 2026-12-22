# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""density.py MODEL.onnx...: weights and multiplications that the masks of the pruned ResNet-18 leave (convolutions except the first), in total and per stage."""
import sys

import numpy as np
import onnx
from onnx import numpy_helper as nh

for path in sys.argv[1:]:
    m = onnx.load(path); init = {t.name: t for t in m.graph.initializer}; st = {}
    for x in m.graph.node:
        k = x.input[0] if x.op_type == "Quant" else None
        if k not in init or len(init[k].dims) != 4 or init[k].dims[1] == 3: continue
        w = nh.to_array(init[k]); V = {64: 1024, 128: 256, 256: 64, 512: 16}[w.shape[0]]; a = st.setdefault(w.shape[0], [0, 0, V]); a[0] += w.size; a[1] += np.count_nonzero(w)
    T = sum(a[0] for a in st.values()); K = sum(a[1] for a in st.values()); MT = sum(a[0] * a[2] for a in st.values()); MK = sum(a[1] * a[2] for a in st.values())
    print("%-34s weights %.4f mults %.4f | per stage kept %s | share of weights %s | share of mults %s" % (path.split("/")[-1], K / T, MK / MT,
          " ".join("%.3f" % (a[1] / a[0]) for a in st.values()), " ".join("%.3f" % (a[0] / T) for a in st.values()), " ".join("%.3f" % (a[0] * a[2] / MT) for a in st.values())))
