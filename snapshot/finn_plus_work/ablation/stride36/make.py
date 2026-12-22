"""2026-12-17: ResNet-18 with the dense weights pruned 1:4 in lanes of stride 12 and of stride 36 (3x3 convolutions; 1x1 keep stride 8), for estimates only.
The weights are not retrained, so the models have no meaningful accuracy."""
import onnx
from onnx import numpy_helper as nh
from finn.util.lane_nm import lane_nm_mask  # run with PYTHONPATH=<tree>/src
for S in (12, 36):
    m = onnx.load("/mnt/data6/finn_plus_work/accuracy/resnet18_dense_ft.onnx"); tot = nz = 0
    for i in m.graph.initializer:
        if i.name.endswith(".weight") and len(i.dims) == 4 and "layer" in i.name:
            w = nh.to_array(i); s = S if w.shape[2] == 3 else 8
            w2 = (w * lane_nm_mask(w, 1, 4, s)).astype(w.dtype); i.CopyFrom(nh.from_array(w2, i.name)); tot += w2.size; nz += (w2 != 0).sum()
    onnx.save(m, f"r18_s{S}.onnx"); print(S, nz / tot)
