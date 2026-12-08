import sys
sys.path.insert(0, "/mnt/data6/finn_plus_work/accuracy/mnv1")
import numpy as np, onnx, torch
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from mnv1_eval import FinnGraph
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(0)
for m in sys.argv[1:]:
    mw = ModelWrapper(m); net = FinnGraph(onnx.load(m)).to(dev)
    for j in range(3):
        x = rng.integers(0, 256, (1, 3, 224, 224)).astype(np.float32)
        ref = execute_onnx(mw, {mw.graph.input[0].name: x})[mw.graph.output[0].name]
        got = net(torch.tensor(x, device=dev)).cpu().numpy()
        print(m.split("/")[-1], j, ref.ravel(), got.ravel(), "equal" if np.array_equal(ref, got) else "DIFFERENT")
