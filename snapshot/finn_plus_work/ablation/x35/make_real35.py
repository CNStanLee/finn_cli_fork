"""X35, placed designs (2026-12-17): all three modes at 2M and 500k FPS for three of the retrained lane 1:4 sets (seeds 0, 1, 2, not chosen by result) and for the dense model itself (9/20/3 % nonzero weights; lane 2:4 costs more than it at the same accuracy).
Expected outputs: QONNX execution of each model on the input of the X34 designs; the old model must give the old expected output."""
import os, re, shutil, sys
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.infer_shapes import InferShapes
A = "/mnt/data6/finn_plus_work/"; X = A + "ablation/x35/"; R = A + "accuracy/pattern_unsw/runs/"; B = A + "ablation/x34/real_{}_UNSW_1of4@{}"
x = np.load(B.format("segment", 500000) + "/input.npy"); old = np.load(B.format("segment", 500000) + "/expected_output.npy")
def out(p):
    m = ModelWrapper(p).transform(InferShapes()); i, o = m.graph.input[0].name, m.graph.output[0].name; sh = m.get_tensor_shape(i)
    return np.stack([execute_onnx(m, {i: v.reshape(sh).astype(np.float32)})[o].reshape(old.shape[1:]) for v in x]).astype(old.dtype)
y = out(A + "accuracy/unsw/unsw_1of4_ft.onnx")
if not (y == old).all(): sys.exit("the old model does not give the old expected output")
print("old model: expected output reproduced")
L = []
for n, p in [(f"lane{s}", R + f"lane_1of4_regrow_w0.003_s{s}.onnx") for s in range(3)] + [("dense", "/mnt/data6/prj/finn_cli_fork/models/cybsec/unsw_nb15-mlp-w2a2.onnx")]:
    y = out(p); print(n, "outputs +1:", int((y > 0).sum()), "of", len(y), "different from the old model:", int((y != old).sum()))
    for m, f in (("segment", 2000000), ("segment", 500000), ("nm", 500000), ("single", 500000), ("nm", 2000000), ("single", 2000000)):
        d = X + f"real_{m}_{n}@{f}"; os.makedirs(d, exist_ok=True)
        shutil.copy2(B.format(m, f) + "/build.yaml", d); assert re.search(rf"(?m)^target_fps: {f}$", open(d + "/build.yaml").read())
        open(d + "/model_path.txt", "w").write(p + "\n"); np.save(d + "/input.npy", x); np.save(d + "/expected_output.npy", y); L.append(d)
open(X + "real.txt", "w").write("\n".join(L) + "\n"); print(len(L), "designs")
