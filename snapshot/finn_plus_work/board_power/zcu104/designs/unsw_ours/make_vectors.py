#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Vectors of the board-power harness for "UNSW Ours" (hgq/hw/uh565_s8p2).

Taken from the in.dat / out.dat that hgq/hgq_hw2.py wrote for the verified RTL simulation of the core (info.json:
sim_checked 2000, sim_errors 0; expected outputs = the Keras model). The inputs are cross-checked here against the
data set: line k is row k of the binarised UNSW-NB15 test set (593 one-bit inputs, input i in bit i).
The N vectors of the stimulus ROM are drawn with a fixed seed from these 2000 verified rows, in random order: the
test set is sorted (its first 256 rows are almost all "normal" and toggle a third fewer input bits from row to row
than the set as a whole), so the first rows would understate the activity. The drawn rows have the row-to-row
toggle rate of the whole test set. The row numbers are written to rows.txt (used by unsw_finn as well).
usage: make_vectors.py [N=256]          (numpy python: /home/changhong/anaconda3/envs/py312brevitas/bin/python)"""
import json
import sys
from pathlib import Path

HW = Path("/mnt/data6/finn_plus_work/hgq/hw/uh565_s8p2")
DATA = Path("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")
here = Path(__file__).resolve().parent
n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
info = json.load(open(HW / "info.json"))
iw, ow = info["in_bits"], info["out_bits"]
ins = [int(s, 16) for s in (HW / "sim" / "in.dat").read_text().split()]
outs = [int(s, 16) for s in (HW / "sim" / "out.dat").read_text().split()]
assert len(ins) == len(outs) == info["sim_checked"] and info["sim_errors"] == 0
import numpy as np
x = np.load(DATA)["test"][:len(ins), :-1].astype(np.int64)
assert x.shape[1] == iw and set(np.unique(x)) <= {0, 1}
rows = [sum(int(e) << k for k, e in enumerate(r)) for r in x]
assert rows == ins, "in.dat is not the data set in file order"
sel = [int(k) for k in np.random.default_rng(2026).permutation(len(ins))[:n]]
(here / "rows.txt").write_text("".join(f"{k}\n" for k in sel))
si, so = [ins[k] for k in sel], [outs[k] for k in sel]
(here / "in.mem").write_text("".join(f"{e:0{(iw + 3) // 4}x}\n" for e in si))
(here / "out.mem").write_text("".join(f"{e:0{(ow + 3) // 4}x}\n" for e in so))
(here / "in2000.mem").write_text("".join(f"{e:0{(iw + 3) // 4}x}\n" for e in ins))
(here / "out2000.mem").write_text("".join(f"{e:0{(ow + 3) // 4}x}\n" for e in outs))
hd = float(np.mean([(x[a] != x[b]).sum() for a, b in zip(sel, sel[1:])]))
print(f"{n} vectors (rows.txt: seeded draw from the {len(ins)} verified rows) -> {here}/in.mem ({iw} bit), out.mem ({ow} bit); "
      f"in.dat identical to the data set rows; mean input bits toggling from vector to vector {hd:.1f}")
print(f"distinct inputs {len(set(si))}, distinct outputs {len(set(so))}; in2000.mem / out2000.mem: all verified rows in order")
