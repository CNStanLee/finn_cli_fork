"""2026-12-17: the trained ResNet-18 1:4 weights (lanes of stride 12) with the inputs of every 3x3
convolution in another fixed order, so that they hold 1:4 in lanes of stride 36. For estimates only:
the order would have to be undone by a reorder buffer of 144 elements in front of the matrix unit,
which the estimates do not contain, and the model as written here computes something else."""
import sys, numpy as np, onnx
from onnx import numpy_helper as nh
from finn.util.lane_nm import finn_matrix, from_finn_matrix
def perm(C, S=12, k=3, M=4):
    p = []
    for w0 in range(0, C, S * k * M):
        for t in range(M):
            for b in range(k): p += [w0 + b * S * M + t * S + j for j in range(S)]
    return np.array(p)
def worst(w, S, M=4):
    R, C = w.shape
    return int((w != 0).reshape(R, C // (S * M), M, S).sum(2).max())
m = onnx.load(sys.argv[1]); n = 0
for i in m.graph.initializer:
    if len(i.dims) == 4 and i.dims[2] == 3 and i.dims[1] * 9 % 144 == 0:
        w = nh.to_array(i); f = finn_matrix(w); p = perm(f.shape[1]); g = f[:, p]
        assert sorted(p) == list(range(f.shape[1]))
        print(i.name, f.shape, "s12", worst(f, 12), "s36", worst(f, 36), "-> s36", worst(g, 36), "fill", round(float((g != 0).mean()) * 4, 3)); n += 1
        i.CopyFrom(nh.from_array(np.ascontiguousarray(from_finn_matrix(g, w.shape)), i.name))
onnx.save(m, "r18_perm36.onnx"); print(n, "layers")
