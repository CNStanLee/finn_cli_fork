# predictions of the QONNX export (Brevitas Quant nodes, executed by qonnx) on the dumped evaluation samples
import sys, numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
d = np.load(sys.argv[1]); m = ModelWrapper(sys.argv[2]); n = int(sys.argv[3])
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.infer_datatypes import InferDataTypes
m = m.transform(InferShapes()).transform(InferDataTypes())
iname, oname = m.graph.input[0].name, m.graph.output[0].name
pred = np.array([execute_onnx(m, {iname: d["x"][k].reshape(1, 1, 1024, 2)})[oname].argmax() for k in range(n)])
y = d["y"][:n]
print(f"{n} samples: qonnx acc {np.mean(pred == y):.4f}, torch acc {np.mean(d['torch_gpu'][:n] == y):.4f}, shipped acc {np.mean(d['shipped'][:n] == y):.4f}; "
      f"qonnx==torch {np.mean(pred == d['torch_gpu'][:n]):.4f}, qonnx==shipped {np.mean(pred == d['shipped'][:n]):.4f}")
