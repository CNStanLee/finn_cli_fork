# Evaluate two intermediate models with a full context dump on the reference input and list the tensors (common names,
# graph order of the first model) that differ, with the fraction of half-integer values at the inputs of Round nodes
import sys
import numpy as np
import onnx
import onnx_ir as ir
import onnx_passes.ops  # noqa
from onnx_passes.passes.runtime import evaluate_model
pa, pb = sys.argv[1:3]
a, b = ir.from_proto(onnx.load(pa)), ir.from_proto(onnx.load(pb))
x = np.load("/mnt/data6/finn_plus_work/accuracy/rml/export_ft_1of4/outputs/radioml/inp.npy")
_, ca = evaluate_model(a, [x], full_context_dump=True, providers=["CPUExecutionProvider"])
_, cb = evaluate_model(b, [x], full_context_dump=True, providers=["CPUExecutionProvider"])
ga = onnx.load(pa).graph
n_shown = 0
for n in ga.node:
    if n.op_type == "Round":
        v = ca.get(n.input[0])
        if v is not None:
            frac = np.abs(np.abs(v - np.floor(v)) - 0.5) < 1e-6
            print(f"Round {n.name}: input {n.input[0]} half-integer fraction {frac.mean():.4f} ({frac.sum()} of {v.size})")
    for o in n.output:
        if o in ca and o in cb and ca[o].shape == cb[o].shape and not np.array_equal(ca[o], cb[o]):
            if n_shown < 8:
                d = np.abs(ca[o].astype(np.float64) - cb[o]); print(f"  DIFF {n.op_type} {o}: {int((d > 0).sum())} elements, max {d.max():.4g}")
            n_shown += 1
print("differing tensors:", n_shown)
