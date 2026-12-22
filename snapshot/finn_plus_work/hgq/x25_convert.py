"""HGQ checkpoint -> FINN+ model through finn.util.hgq_import, with 20 test vectors for the RTL check of the build.
The inputs are those the first quantizer leaves (truncated to the formats of the traced program); the expected outputs are the Keras model's.
usage: x20_convert.py CKPT.keras OUTDIR jsc|unsw CLK_NS"""
import os
import sys
os.environ["KERAS_BACKEND"] = "torch"
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the GPU belongs to other jobs
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
import numpy as np
import torch
import keras
import hgq  # noqa: F401
from finn.util.hgq_import import import_hgq_model
from finn.custom_op.fpgadataflow.rtl.da_codegen import program_from_string
from qonnx.core.onnx_exec import execute_onnx
from qonnx.custom_op.registry import getCustomOp

torch.set_num_threads(2)
ck, out, data, clk = sys.argv[1:]
m = keras.models.load_model(ck, compile=False)
if data == "unsw":
    u = np.load("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")["test"]
    x, y, kif = u[:, :-1].astype(np.float32), u[:, -1].astype(int), (0, 1, 0)
else:
    d = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
    x, y, kif = d["xte"].astype(np.float32), d["yte"], None
ref = np.asarray(m.predict(x, batch_size=16600, verbose=0))
acc = float(((ref[:, 0] > 0) == y).mean()) if data == "unsw" else float((ref.argmax(1) == y).mean())
f = import_hgq_model(m, inputs_kif=kif, clk_ns=float(clk))
comb = program_from_string(getCustomOp(f.graph.node[1]).get_nodeattr("program"))
k, i, fr = (np.asarray(v).reshape(-1) for v in comb.inp_kifs)
n = 20
if os.environ.get("DA_CUT"):  # budget per pipeline stage instead of the one derived from the clock
    getCustomOp(f.graph.node[1]).set_nodeattr("da_latency_cutoff", float(os.environ["DA_CUT"]))
getCustomOp(f.graph.node[1]).set_nodeattr("exec_mode", "cppsim")  # evaluates the program in software
scale = 2.0 ** fr
lo, span = -k * 2.0**i, (k + 1.0) * 2.0**i
xq = np.floor(x[:n].astype(np.float64) * scale) / scale
xq = np.where(k + i + fr > 0, (xq - lo) % span + lo, 0.0).astype(np.float32)
err = 0
for a, b in zip(xq, ref[:n]):
    err += int((execute_onnx(f, {"global_in": a[None]})["global_out"].reshape(-1) != b.reshape(-1)).sum())
getCustomOp(f.graph.node[1]).set_nodeattr("exec_mode", "")
f.save(out + "/model.onnx")
np.save(out + "/input.npy", xq)
np.save(out + "/expected_output.npy", ref[:n].astype(np.float32))
s = getCustomOp(f.graph.node[1])
print(f"accuracy {acc:.4f}, {s.get_nodeattr('inputDataType')} x {x.shape[1]} -> {s.get_nodeattr('outputDataType')} x {ref.shape[1]}, {n} vectors, {err} mismatches")
