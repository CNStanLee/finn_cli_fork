"""X43 (2026-12-18): the 10 designs of X34/X35 whose estimate the input reordering improves (X42: every N:M-only design that changed, and
single_lane1@1M), placed with tree x42 (= x39 + feature/sfcsr-reorder). Same build.yaml, model and vectors as the original, which was
placed with tree x34 or is queued in x9-real35c. The single designs that X42 makes worse (lane0/1/2 at 2M and 5M: the first layer leaves
its fused chain) are not rebuilt."""
import os, shutil
A = "/mnt/data6/finn_plus_work/ablation/"; L = []
for k in ("x34/real_nm_UNSW_1of4@2000000", "x34/real_nm_UNSW_1of4@5000000", "x35/real_nm_lane0@2000000", "x35/real_nm_lane1@2000000",
          "x35/real_nm_lane2@2000000", "x35/real_nm_lane0@5000000", "x35/real_nm_lane1@5000000", "x35/real_nm_lane2@5000000",
          "x35/real_nm_lane1@1000000", "x35/real_single_lane1@1000000"):
    src = A + k; d = A + "x43/" + os.path.basename(k); os.makedirs(d, exist_ok=True)
    for n in ("build.yaml", "model_path.txt", "input.npy", "expected_output.npy"):
        if os.path.exists(src + "/" + n): shutil.copy2(src + "/" + n, d)
    assert os.path.exists(d + "/build.yaml") and os.path.exists(d + "/input.npy"), d
    open(d + "/old.txt", "w").write(src + "\n"); L.append(d)
open(A + "x43/real.txt", "w").write("\n".join(L) + "\n"); print(len(L), "designs")
