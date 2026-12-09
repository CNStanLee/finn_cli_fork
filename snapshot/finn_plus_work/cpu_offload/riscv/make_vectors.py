# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""vectors.bin (make_kernels.py: n, n_in, n_out, X int32[n][n_in], Y int32[n][n_out]) -> C header for bare metal.
usage: python make_vectors.py VECTORS_BIN OUT_H [N]"""
import sys
import numpy as np

b = np.fromfile(sys.argv[1], dtype=np.int32)
n, ni, no = (int(v) for v in b[:3])
X = b[3:3 + n * ni].reshape(n, ni)
Y = b[3 + n * ni:3 + n * ni + n * no].reshape(n, no)
m = int(sys.argv[3]) if len(sys.argv) > 3 else n
L = ["#pragma once", "#include <stdint.h>", f"#define VN {m}", f"#define VIN {ni}", f"#define VOUT {no}",
     "__attribute__((section(\".vectors\"))) const int32_t VX[VN][VIN] = {"]
L += ["{" + ",".join(map(str, r)) + "}," for r in X[:m]]
L += ["};", "__attribute__((section(\".vectors\"))) const int32_t VY[VN][VOUT] = {"]
L += ["{" + ",".join(map(str, r)) + "}," for r in Y[:m]]
L += ["};", "__attribute__((section(\".vbss\"))) int32_t OUT[VN][VOUT];   /* outputs of the timed loop */"]
open(sys.argv[2], "w").write("\n".join(L) + "\n")
print(f"{sys.argv[2]}: {m} of {n} samples, {ni} inputs, {no} outputs")
