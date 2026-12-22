# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Where the dense ResNet-18 with RTL units and DSP blocks saves its LUTs at 500 frames per second: the HLS units keep the input vector in registers behind a multiplexer (finn-hlslib mvau.hpp, inputBuf partitioned completely), the RTL units in a replay buffer.
Placed LUTs per unit from paper_builds/util_hier, folding from auto_folding_config.json, width of the layers from the network.  Fit: LUT_hls - LUT_rtl = a * bits of the vector + b * lanes + c."""
import glob, json, re
import numpy as np
B = "/mnt/data6/finn_plus_work/paper_builds/"
MW = [576] * 4 + [64, 576] + [1152] * 3 + [128, 1152] + [2304] * 3 + [256, 2304] + [4608] * 3
def read(b):
    c = json.load(open(glob.glob(f"{B}{b}/output/report/auto_folding_config.json")[0])); r = {}
    for l in open(f"{B}util_hier/{b}.rpt"):
        m = re.match(r"\|\s+(MVAU_\w+?_\d+)\s+\|[^|]*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)", l)
        if m and m[1] not in r: r[m[1]] = [int(m[k]) for k in (2, 3, 4, 5, 6)]
    return c, r
ch, rh = read("r18_dense"); cr, rr = read("r18_dense_rtl"); X, y, rows = [], [], []
for i, w in enumerate(MW):
    a, b = f"MVAU_hls_{i}", f"MVAU_rtl_{i + 1}"; p, s = ch[a]["PE"], ch[a]["SIMD"]; assert (p, s) == (cr[b]["PE"], cr[b]["SIMD"]), (a, b)
    d = rh[a][0] - rr[b][0]; words = w // s; X.append([w * 3, p * s, 1]); y.append(d); rows.append((a, w, p, s, words, rh[a][0], rr[b][0], d, rh[a][4], rr[b][4]))
X, y = np.array(X, float), np.array(y, float); k, *_ = np.linalg.lstsq(X, y, rcond=None); fit = X @ k
print("unit MW PE SIMD words | LUT hls rtl diff | FF hls rtl | fit")
for r, f in zip(rows, fit): print(*r, "%.0f" % f)
print("LUT per bit of the vector %.3f, per lane %.2f, fixed %.0f; R2 %.4f" % (*k, 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
print("difference of the 19 units %d, of the input vector %.0f (%.0f %%), of the lanes %.0f, fixed %.0f" % (y.sum(), (X[:, 0] * k[0]).sum(), 100 * (X[:, 0] * k[0]).sum() / y.sum(), (X[:, 1] * k[1]).sum(), k[2] * len(y)))
print("whole design 84376 - 50223 =", 84376 - 50223)
