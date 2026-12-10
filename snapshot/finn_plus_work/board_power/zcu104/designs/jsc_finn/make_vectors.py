#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Vectors of the board-power harness for "JSC FINN" (jsc_chain/D_w8a4_dense, FINN stitched IP).

Inputs: the first N JSC test vectors, quantised as jsc/sim.py does it (int8, 5 fractional bits), 16 x 8 bit packed
with input 0 in the least significant byte. Expected outputs: the integer network (jsc/nets/D_w8a4_dense.npz, the
model exported to FINN), 5 x 15 bit (FINN's output type is INT15; the 80-bit beat is zero-padded), output 0 in the
least significant bits. The integer network is checked here
against FINN's own reference vector (input.npy -> expected_output.npy); that vector also goes into in1.mem /
out1.mem for a simulation of its own. That the RTL agrees with these values is shown by the harness simulation.
usage: make_vectors.py [N=256]          (numpy python: /home/changhong/anaconda3/envs/py312brevitas/bin/python)"""
import sys
from pathlib import Path
import numpy as np

D = Path("/mnt/data6/finn_plus_work/jsc_chain/D_w8a4_dense")
net = np.load("/mnt/data6/finn_plus_work/jsc/nets/D_w8a4_dense.npz")
data = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
here = Path(__file__).resolve().parent
n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
ib, fi, ab, L = int(net["ib"]), int(net["fi"]), int(net["ab"]), int(net["n"])
ISL, OSL = 8, 15      # FINN minimised the output to INT15: 5 x 15 bit, padded with zeros to the 80-bit stream


def forward(x):
    v = x.astype(np.int64)
    for i in range(L):
        v = v @ net[f"w{i}"].astype(np.int64).T + net[f"b{i}"].astype(np.int64)
        if i < L - 1:
            s = int(net["shifts"][i])
            v = np.clip((v + (1 << (s - 1))) >> s, 0, 2**ab - 1)
    return v


def pack(rows, slot):
    return [sum((int(e) & (2**slot - 1)) << (k * slot) for k, e in enumerate(r)) for r in rows]


assert "in_trim" not in net and not any(f"trim{i}" in net for i in range(L))
xr, yr = np.load(D / "input.npy").astype(np.int64), np.load(D / "expected_output.npy").astype(np.int64)
assert np.array_equal(forward(xr), yr), "the integer network does not reproduce FINN's reference vector"
x = np.clip(np.round(data["xte"][:n].astype(np.float64) * 2**fi), -(2 ** (ib - 1)), 2 ** (ib - 1) - 1).astype(np.int64)
y = forward(x)
assert x.shape[1] * ISL == 128 and y.shape[1] * OSL <= 80 and np.abs(y).max() < 2 ** (OSL - 1) and np.abs(yr).max() < 2 ** (OSL - 1)
for name, rows, slot, w in (("in.mem", x, ISL, 128), ("out.mem", y, OSL, 80), ("in1.mem", xr, ISL, 128), ("out1.mem", yr, OSL, 80)):
    (here / name).write_text("".join(f"{e:0{(w + 3) // 4}x}\n" for e in pack(rows, slot)))
acc = float((y.argmax(1) == data["yte"][:n]).mean())
print(f"{n} vectors -> {here}/in.mem (128 bit), out.mem (80 bit); reference vector of the FINN build reproduced; "
      f"accuracy on these vectors {acc:.3f}; distinct outputs {len(set(pack(y, OSL)))}")
