"""X35, placed designs, second part (2026-12-17): the retrained lane 1:4 sets (seeds 0, 1, 2) at 100k, 1M and 5M FPS, so that the whole table of X34 exists for them too.
The mix at 1M and 5M has the estimate of the 2M design (checked here) and is not built again. Inputs and expected outputs are those of make_real35.py."""
import os, re, shutil
A = "/mnt/data6/finn_plus_work/"; X = A + "ablation/x35/"
sig = lambda m, s, f: "".join(open(X + f"est_{m}_lane{s}@{f}/output/report/" + r).read() for r in ("estimate_layer_resources.json", "estimate_layer_cycles.json"))
for s in range(3):
    for f in (1000000, 5000000): assert sig("segment", s, f) == sig("segment", s, 2000000), (s, f)
L = []
for s in range(3):
    old = X + f"real_segment_lane{s}@500000/"
    for m, f in (("segment", 100000), ("nm", 100000), ("single", 100000), ("nm", 5000000), ("single", 5000000), ("nm", 1000000), ("single", 1000000)):
        assert all(sig(m, s, f) != sig(m, s, g) for g in (500000, 2000000)), (m, s, f)
        d = X + f"real_{m}_lane{s}@{f}"; os.makedirs(d)
        shutil.copy2(A + f"ablation/x34/real_{m}_UNSW_1of4@{f}/build.yaml", d); assert re.search(rf"(?m)^target_fps: {f}$", open(d + "/build.yaml").read())
        for n in ("model_path.txt", "input.npy", "expected_output.npy"): shutil.copy2(old + n, d)
        assert f"_s{s}.onnx" in open(d + "/model_path.txt").read(); L.append(d)
open(X + "real_c.txt", "w").write("\n".join(L) + "\n"); print(len(L), "designs")
