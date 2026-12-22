"""X38, placed designs: the choices per layer that change when a DSP counts 133 LUTs (d2w8 at 5M and 10M FPS). Build files and vectors of X34, tree x38, the weight comes from the folder name."""
import os, shutil
A = "/mnt/data6/finn_plus_work/ablation/"; L = []
for f in (5000000, 10000000):
    s = A + f"x34/real_{{}}_d2w8_a4_s85_i8@{f}"
    src = next(p for p in (s.format("single"), s.format("nm")) if os.path.exists(p + "/input.npy"))
    d = A + f"x38/w133/real_single_d2w8_a4_s85_i8@{f}"; os.makedirs(d, exist_ok=True)
    for n in ("model_path.txt", "input.npy", "expected_output.npy"): shutil.copy2(src + "/" + n, d)
    t = open(A + f"x34/real_single_d2w8_a4_s85_i8@{f}/build.yaml").read(); open(d + "/build.yaml", "w").write(t)
    assert f"target_fps: {f}\n" in t and "da_mvau_unroll_fused: false" in t
    L.append(d)
open(A + "x38/real.txt", "w").write("\n".join(L) + "\n"); print(len(L), "designs")
