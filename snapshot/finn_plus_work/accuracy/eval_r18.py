"""Top-1 accuracy of the ResNet-18 W3A3 CIFAR-100 QONNX models on the CIFAR-100 test set.

usage: python eval_r18.py MODEL.onnx [N_IMAGES] [BATCH]
Inputs normalized as the FINN+ driver does (x/255 - CIFAR-10 mean) / CIFAR-10 std, NCHW float.
"""
import sys
import time
import pickle
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.infer_shapes import InferShapes

DATA = "/mnt/data6/archive/prj_bk1/SNOWS/CNN_pruning/datasets/cifar-100-python/test"
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.2470, 0.2435, 0.2616], np.float32).reshape(1, 3, 1, 1)

path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
bs = int(sys.argv[3]) if len(sys.argv) > 3 else 250
with open(DATA, "rb") as f:
    d = pickle.load(f, encoding="bytes")
x = d[b"data"][:n].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
x = (x - MEAN) / STD
y = np.array(d[b"fine_labels"][:n])

m = ModelWrapper(path)
iname, oname = m.graph.input[0].name, m.graph.output[0].name
m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = bs
m.graph.output[0].type.tensor_type.shape.dim[0].dim_value = bs
del m.graph.value_info[:]
# the Reshape before the classifier has a fixed batch of 1 in its shape constant
for node in m.graph.node:
    if node.op_type == "Reshape":
        s = m.get_initializer(node.input[1])
        if s is not None and s[0] == 1:
            s = s.copy(); s[0] = bs
            m.set_initializer(node.input[1], s)
m = m.transform(InferShapes())
correct, t0 = 0, time.time()
for i in range(0, n, bs):
    xb = x[i:i + bs]
    if len(xb) < bs:
        xb = np.concatenate([xb, np.zeros((bs - len(xb),) + xb.shape[1:], np.float32)])
    out = execute_onnx(m, {iname: xb})[oname][: min(bs, n - i)]
    correct += int((out.argmax(1) == y[i:i + bs]).sum())
    print(f"{i + len(out)} images, top-1 {correct / (i + len(out)) * 100:.2f}%, {time.time() - t0:.0f}s", flush=True)
print(f"RESULT {path} n={n} top1={correct / n * 100:.2f}")
