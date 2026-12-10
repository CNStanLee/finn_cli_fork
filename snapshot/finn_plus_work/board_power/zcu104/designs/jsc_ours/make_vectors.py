#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Vectors of the board-power harness for "JSC Ours".

Takes the first N lines of the in.dat / out.dat that jsc/sim.py wrote for the verified RTL simulation of the core and
(when numpy and the network are available) recomputes them with sim.py's integer model as a cross-check.
usage: make_vectors.py [N=256]          (numpy python: /home/changhong/anaconda3/envs/py312brevitas/bin/python)"""
import json
import sys
from pathlib import Path

HW = Path("/mnt/data6/finn_plus_work/jsc/hw/L_d1w8g_a4_s90_dac2")
NET = Path("/mnt/data6/finn_plus_work/jsc/nets/L_d1w8g_a4_s90.npz")
DATA = Path("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
here = Path(__file__).resolve().parent
n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
info = json.load(open(HW / "info.json"))
iw, ow, isl, osl = info["in_bits"], info["out_bits"], info["in_slot"], info["out_slot"]


def model(count):
    """sim.py's packing and integer network (JSC branch), first `count` test vectors."""
    import numpy as np
    net, d = np.load(NET), np.load(DATA)
    ib, fi, ab, L = int(net["ib"]), int(net["fi"]), int(net["ab"]), int(net["n"])
    x = np.clip(np.round(d["xte"][:count].astype(np.float64) * 2**fi), -(2 ** (ib - 1)), 2 ** (ib - 1) - 1).astype(np.int64)
    it = net["in_trim"].astype(np.int64) if "in_trim" in net else 0
    v = (x >> it) << it
    for i in range(L):
        v = v @ net[f"w{i}"].astype(np.int64).T + net[f"b{i}"].astype(np.int64)
        if i < L - 1:
            t = net[f"trim{i}"].astype(np.int64) if f"trim{i}" in net else 0
            s = int(net["shifts"][i]) + t
            v = np.clip((v + (1 << (s - 1))) >> s, 0, (2**ab - 1) >> t) << t
    assert iw == isl * x.shape[1] and ow == osl * v.shape[1], (iw, isl, ow, osl)
    ins = [sum((int(e) & (2**isl - 1)) << (k * isl) for k, e in enumerate(row)) for row in x]
    outs = [sum((int(e) & (2**osl - 1)) << (k * osl) for k, e in enumerate(row)) for row in v]
    return ins, outs


src = "sim.py .dat files"
try:
    ins = [int(s, 16) for s in (HW / "sim" / "in.dat").read_text().split()][:n]
    outs = [int(s, 16) for s in (HW / "sim" / "out.dat").read_text().split()][:n]
    assert len(ins) == n and len(outs) == n
except (OSError, AssertionError):
    ins, outs = model(n)
    src = "regenerated with sim.py's model"
else:
    try:
        mi, mo = model(n)
        assert mi == ins and mo == outs, "the .dat files differ from the integer model"
        src += ", identical to the recomputed integer model"
    except ImportError:
        src += " (numpy not available: not cross-checked)"
assert all(0 <= e < 2**iw for e in ins) and all(0 <= e < 2**ow for e in outs)
(here / "in.mem").write_text("".join(f"{e:0{(iw + 3) // 4}x}\n" for e in ins))
(here / "out.mem").write_text("".join(f"{e:0{(ow + 3) // 4}x}\n" for e in outs))
print(f"{n} vectors -> {here}/in.mem ({iw} bit), out.mem ({ow} bit); source: {src}")
print(f"distinct inputs {len(set(ins))}, distinct outputs {len(set(outs))}")
