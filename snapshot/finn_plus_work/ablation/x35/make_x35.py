"""X35 (2026-12-17): do the choices and savings on UNSW-NB15 hold for other weights? Estimates only, tree run/x34-final.
Weights: lane 1:4 retrained with a working learning rate (ten seeds, accuracy/pattern_unsw), the adjacent pattern, and the dense model and its retrained versions, which are 9/20/3 % nonzero by themselves."""
import os, re, shutil
A = "/mnt/data6/finn_plus_work/"; X = A + "ablation/x35/"; R = A + "accuracy/pattern_unsw/runs/"
nets = {f"lane{s}": R + f"lane_1of4_regrow_w0.003_s{s}.onnx" for s in range(10)}
nets |= {f"adj{s}": R + f"adj_1of4_regrow_w0.003_s{s}.onnx" for s in range(3)}
nets |= {f"dense{s}": R + f"dense_1of1_regrow_w0.0003_s{s}.onnx" for s in range(3)}
nets |= {"old": A + "accuracy/unsw/unsw_1of4_ft.onnx", "dense": "/mnt/data6/prj/finn_cli_fork/models/cybsec/unsw_nb15-mlp-w2a2.onnx"}
L = []
for f in (2000000, 500000, 100000):
    for n, p in nets.items():
        assert os.path.exists(p), p
        for m in ("segment", "nm", "single"):
            d = X + f"est_{m}_{n}@{f}"
            src = A + f"ablation/x34/est_{m}_UNSW_1of4@{f}"
            if not os.path.exists(d):
                os.makedirs(d); shutil.copy2(src + "/build.yaml", d); open(d + "/model_path.txt", "w").write(p + "\n")
            assert re.search(rf"(?m)^target_fps: {f}$", open(d + "/build.yaml").read()), d
            L.append(d)
open(X + "est.txt", "w").write("\n".join(L) + "\n"); print(len(L))
