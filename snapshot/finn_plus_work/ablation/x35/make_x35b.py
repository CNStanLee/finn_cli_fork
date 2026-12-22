"""X35, second part: 2:4, 2:8 and 1:8 (2026-12-17): do the choices and savings on UNSW-NB15 hold for other weights? Estimates only, tree run/x34-final.
Weights: lane 1:4 retrained with a working learning rate (ten seeds, accuracy/pattern_unsw), the adjacent pattern, and the dense model and its retrained versions, which are 9/20/3 % nonzero by themselves."""
import os, re, shutil
A = "/mnt/data6/finn_plus_work/"; X = A + "ablation/x35/"; R = A + "accuracy/pattern_unsw/runs/"
nets = {f"lane{q}_{s}": R + f"lane_{q}_regrow_w0.003_s{s}.onnx" for q in ("2of4", "2of8", "1of8") for s in range(5)}
L = []
for f in (2000000, 500000):
    for n, p in nets.items():
        assert os.path.exists(p), p
        for m in ("segment", "nm", "single"):
            d = X + f"est_{m}_{n}@{f}"
            src = A + f"ablation/x34/est_{m}_UNSW_1of4@{f}"
            if not os.path.exists(d):
                os.makedirs(d); shutil.copy2(src + "/build.yaml", d); open(d + "/model_path.txt", "w").write(p + "\n")
            assert re.search(rf"(?m)^target_fps: {f}$", open(d + "/build.yaml").read()), d
            L.append(d)
open(X + "est_b.txt", "w").write("\n".join(L) + "\n"); print(len(L))
