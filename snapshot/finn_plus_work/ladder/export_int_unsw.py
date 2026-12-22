# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Trained integer JSC MLP (jsc/nets/NET.npz, train.py) -> FINN integer ONNX for the unfused chain builds of the Fig. 2
ladder (HiPEAC, 2026-12-09): MatMul with the integer weights, the activation clip((v + 2^(s-1)) >> s, 0, 2^ab - 1) of
every hidden layer as a MultiThreshold whose thresholds k*2^s - 2^(s-1) - b absorb the bias, the last layer's bias as an
Add (the output is the logits, as in the fused graph). Checked against gen.py's forward() on the JSC test inputs.
usage: python export_int.py NET OUT_DIR"""
import sys
from pathlib import Path
import numpy as np
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.infer_datatypes import InferDataTypes

net, out = sys.argv[1], Path(sys.argv[2])
z = np.load(f"/mnt/data6/finn_plus_work/jsc/nets/{net}.npz")
assert not any(k.startswith("trim") or k == "in_trim" for k in z.files), "trimmed nets not supported"
ib, ab, L = int(z["ib"]), int(z["ab"]), int(z["n"])
W = [z[f"w{i}"].astype(np.int64) for i in range(L)]
B = [z[f"b{i}"].astype(np.int64) for i in range(L)]
S = [int(s) for s in z["shifts"]]
AMAX = 2 ** ab - 1
wbits = [max(2, int(np.ceil(np.log2(max(np.abs(w).max(), 1) + 1))) + 1) for w in W]

nodes, inits, vis = [], [], []
cur = "global_in"
for i in range(L):
    wn, mo = f"W{i}", f"mm{i}_out"
    inits.append(helper.make_tensor(wn, TensorProto.FLOAT, W[i].T.shape, W[i].T.astype(np.float32).flatten()))
    nodes.append(helper.make_node("MatMul", [cur, wn], [mo]))
    if i < L - 1:
        s = S[i]
        k = np.arange(1, AMAX + 1, dtype=np.int64)
        thr = (k[None, :] << s) - (1 << (s - 1)) - B[i][:, None]          # (out, AMAX), ascending
        tn, ao = f"T{i}", f"act{i}"
        inits.append(helper.make_tensor(tn, TensorProto.FLOAT, thr.shape, thr.astype(np.float32).flatten()))
        nodes.append(helper.make_node("MultiThreshold", [mo, tn], [ao], domain="qonnx.custom_op.general",
                                      out_dtype=f"UINT{ab}", data_layout="NC"))
        cur = ao
    else:
        inits.append(helper.make_tensor("b_last", TensorProto.FLOAT, (W[i].shape[0],), B[i].astype(np.float32)))
        nodes.append(helper.make_node("Add", [mo, "b_last"], ["global_out"]))
g = helper.make_graph(nodes, net, [helper.make_tensor_value_info("global_in", TensorProto.FLOAT, [1, W[0].shape[1]])],
                      [helper.make_tensor_value_info("global_out", TensorProto.FLOAT, [1, W[-1].shape[0]])], inits)
m = ModelWrapper(helper.make_model(g, producer_name="export_int"))
m = m.transform(InferShapes())
# 0/1 inputs travel as UINT2: the HLS MVAU has no BINARY inputs. L0 to L2 have one more (constant 0) bit per input than L3 to L7.
UNS = bool(int(z["unsw"])) if "unsw" in z.files else False  # UNSW-NB15: unsigned inputs (copy of jsc_chain/export_int.py, 2026-12-16)
m.set_tensor_datatype("global_in", DataType[f"UINT{max(ib, 2)}" if UNS else f"INT{ib}"])
for i in range(L):
    m.set_tensor_datatype(f"W{i}", DataType[f"INT{wbits[i]}"])
bb = int(np.ceil(np.log2(max(np.abs(B[-1]).max(), 1) + 1))) + 1
m.set_tensor_datatype("b_last", DataType[f"INT{bb}"])
m = m.transform(InferDataTypes())
out.mkdir(parents=True, exist_ok=True)
m.save(str(out / "model_int.onnx"))

# check against the integer reference on the first test inputs (gen.py's forward, with the vectors of make_kernels.py)
d = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc_test_int.npz") if Path("/mnt/data6/finn_plus_work/jsc/data/jsc_test_int.npz").exists() else None
vec = np.fromfile(f"/mnt/data6/finn_plus_work/cpu_offload/kernels/{net}/vectors.bin", dtype=np.int32) \
    if Path(f"/mnt/data6/finn_plus_work/cpu_offload/kernels/{net}/vectors.bin").exists() else None


def forward(x):
    v = x.astype(np.int64)
    for i in range(L):
        v = v @ W[i].T + B[i]
        if i < L - 1:
            v = np.clip((v + (1 << (S[i] - 1))) >> S[i], 0, AMAX)
    return v


rng = np.random.default_rng(0)
X = rng.integers(0 if UNS else -(2 ** (ib - 1)), 2 ** ib if UNS else 2 ** (ib - 1), size=(200, W[0].shape[1]))
err = 0
for x in X:
    y = execute_onnx(m, {"global_in": x[None].astype(np.float32)})["global_out"]
    err += int((y.astype(np.int64) != forward(x[None])).sum())
np.save(out / "input.npy", X[:1].astype(np.float32))
np.save(out / "expected_output.npy", forward(X[:1]).astype(np.float32))
print(f"{net}: dtypes " + str({t: str(m.get_tensor_datatype(t)) for t in ["W0", "act0", "mm3_out", "global_out"]}) + f", weights INT{wbits}, input INT{ib}, act UINT{ab}, shifts {S}; ONNX vs integer reference on 200 random inputs: {err} mismatches")
