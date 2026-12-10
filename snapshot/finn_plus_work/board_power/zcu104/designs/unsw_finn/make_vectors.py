#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Vectors of the board-power harness for "UNSW FINN" (archived original-FINN build
unsw_fc_w2_a2_1000_unfold_test20_na: unpruned W2A2 MLP, fully unrolled).

The archived build has no reference vectors. The reference here is FINN's own streamlined model of that build
(intermediate_models/step_streamline.onnx), executed with qonnx:
  float input [1, 600] -> MultiThreshold (the software part of the deployment, see dataflow_parent.onnx)
  -> INT2 [1, 600] -> the hardware (MatMul / MultiThreshold x 4) -> BIPOLAR [1, 1]
Inputs: the same rows of the binarised UNSW-NB15 test set as unsw_ours (designs/unsw_ours/rows.txt), 593 features
padded to 600 and made bipolar (2x - 1), which is the convention of the model: it gives 89 % accuracy on 1500
random test rows, the other encodings 54 % (checked again below on the first 1000 rows of the random draw).
Hardware input beat: 600 x 2 bit (two's complement, values -2 / +1), element 0 in the least significant bits;
output beat: 8 bit, bit 0 = 1 for +1 (attack), 0 for -1.
usage: make_vectors.py      (python with qonnx: /mnt/data6/prj/finn_cli_fork/.venv/bin/python)"""
import sys
from pathlib import Path
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx

A = Path("/mnt/data6/archive/prj_bk2/finn/finn/script/EF_US/casestudy2/rtlsim_output/unsw_fc_w2_a2_1000_unfold_test20_na")
here = Path(__file__).resolve().parent
sel = [int(v) for v in (here.parent / "unsw_ours" / "rows.txt").read_text().split()]
n = len(sel)
u = np.load("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")["test"]
x01, lab = u[:, :-1].astype(np.float32), u[:, -1].astype(np.int64)
m = ModelWrapper(str(A / "intermediate_models" / "step_streamline.onnx"))
iname, oname = m.graph.input[0].name, m.graph.output[0].name
first = m.graph.node[0]
assert first.op_type == "MultiThreshold" and m.graph.node[1].op_type == "MatMul"
hw_in = first.output[0]


def run(row):
    ctx = execute_onnx(m, {iname: row.reshape(1, 600)}, return_full_exec_context=True)
    return ctx[hw_in].reshape(-1), ctx[oname].reshape(-1)


def encode(rows):       # pad the binary features with zeros, then 2x - 1
    return 2 * np.pad(rows, [(0, 0), (0, 7)]) - 1


chk = np.random.default_rng(1).choice(len(u), 1000, replace=False)
pred = np.array([run(r)[1][0] for r in encode(x01[chk])])
acc = float(((pred > 0).astype(np.int64) == lab[chk]).mean())
assert acc > 0.85, f"accuracy {acc}: wrong input convention"
hin, hout = zip(*(run(r) for r in encode(x01[sel])))
hin, hout = np.array(hin), np.array(hout)
assert set(np.unique(hin)) <= {-2.0, 1.0} and set(np.unique(hout)) <= {-1.0, 1.0}, (np.unique(hin), np.unique(hout))
ins = [sum((int(e) & 3) << (2 * k) for k, e in enumerate(r)) for r in hin]
outs = [int(r[0] > 0) for r in hout]
(here / "in.mem").write_text("".join(f"{e:0300x}\n" for e in ins))
(here / "out.mem").write_text("".join(f"{e:02x}\n" for e in outs))
agree = float(np.mean(np.array(outs) == lab[sel]))
print(f"{n} vectors (rows of unsw_ours/rows.txt) -> {here}/in.mem (1200 bit), out.mem (8 bit); model accuracy on 1000 random "
      f"test rows {acc:.3f}; hardware input values {sorted(set(np.unique(hin)))}; outputs: {sum(outs)} of {n} positive, "
      f"{agree:.3f} equal to the labels; distinct inputs {len(set(ins))}")
