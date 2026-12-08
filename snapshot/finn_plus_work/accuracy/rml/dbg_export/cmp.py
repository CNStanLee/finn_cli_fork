# Compare two intermediate models of onnx-passes on the reference input and on 2000 eval samples
import sys
import numpy as np
import onnx_ir as ir
import onnx
import onnx_passes.ops  # noqa: registers the custom domain
from onnx_passes.passes.runtime import evaluate_model
a, b = (ir.from_proto(onnx.load(p)) for p in sys.argv[1:3])
ref = np.load("/mnt/data6/finn_plus_work/accuracy/rml/export_ft_1of4/outputs/radioml/inp.npy")
d = np.load("/mnt/data6/finn_plus_work/accuracy/rml/eval2000.npz")
xs = [ref] + [d["x"][i:i + 1].reshape(ref.shape).astype(np.float32) for i in range(int(sys.argv[3]))]
prov = {"providers": ["CPUExecutionProvider"]}
errs, flips = [], 0
for x in xs:
    pa, _ = evaluate_model(a, [x], **prov)
    pb, _ = evaluate_model(b, [x], **prov)
    errs.append(float(np.abs(pa[0] - pb[0]).max()))
    flips += int(pa[0].argmax() != pb[0].argmax())
errs = np.array(errs)
print(f"reference input: max abs error {errs[0]:.4f}")
print(f"{len(errs) - 1} eval samples: errors > 0: {(errs[1:] > 0).sum()}, > 0.5: {(errs[1:] > 0.5).sum()}, max {errs[1:].max():.4f}, argmax flips {flips}")
