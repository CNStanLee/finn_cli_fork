"""X35, third part (2026-12-17): the retrained lane 1:4 weights, seeds 0 to 2, at 1M and 5M FPS as well. Estimates only, tree run/x34-final."""
import os, re, shutil
A = "/mnt/data6/finn_plus_work/"; X = A + "ablation/x35/"; R = A + "accuracy/pattern_unsw/runs/"
L = []
for f in (1000000, 5000000):
    for s in range(3):
        p = R + f"lane_1of4_regrow_w0.003_s{s}.onnx"; assert os.path.exists(p), p
        for m in ("segment", "nm", "single"):
            d = X + f"est_{m}_lane{s}@{f}"
            src = A + f"ablation/x34/est_{m}_UNSW_1of4@{f}"
            if not os.path.exists(d):
                os.makedirs(d); shutil.copy2(src + "/build.yaml", d); open(d + "/model_path.txt", "w").write(p + "\n")
            assert re.search(rf"(?m)^target_fps: {f}$", open(d + "/build.yaml").read()), d
            L.append(d)
open(X + "est_c.txt", "w").write("\n".join(L) + "\n"); print(len(L))
