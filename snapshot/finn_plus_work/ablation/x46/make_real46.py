"""X46 (2026-12-18): every small design whose X44 estimate changes when weight memories of up to 64 words count as LUTRAM (30 of 84),
placed with tree x42 through ../x45/fold_pilot.py, so the sparse layers it folds so get ram_style "distributed". The two X45 pilots
(nm_lane1@2M, nm_UNSW_1of4@2M) are not repeated. Same build.yaml, model and vectors as the placed original; a design never placed
(segment@1M, which reused the 2M fused design) takes the build.yaml of its X42 estimate and the vectors of a placed design of the same model."""
import glob, os, re, shutil, subprocess, sys
A = "/mnt/data6/finn_plus_work/ablation/"
out = subprocess.run([sys.executable, A + "x44/cmp44.py"], capture_output=True, text=True).stdout
names = [m.group(1) for m in re.finditer(r"^\s+(est_x3[45]_\S+)\s+eq.*lr64\s+([+-][\d.]+)%", out, re.M) if float(m.group(2)) != 0]
L = []
for n in names:
    if n in ("est_x35_nm_lane1@2000000", "est_x34_nm_UNSW_1of4@2000000"):
        continue
    grp, rest = n[4:7], n[8:]
    src = A + grp + "/real_" + rest
    d = A + "x46/real_" + rest
    os.makedirs(d, exist_ok=True)
    if os.path.exists(src + "/build.yaml"):
        for f in ("build.yaml", "model_path.txt", "input.npy", "expected_output.npy"):
            shutil.copy2(src + "/" + f, d)
        old = src
    else:
        e = A + "x42/" + n
        shutil.copy2(e + "/model_path.txt", d)
        model = open(e + "/model_path.txt").read().strip()
        sib = [s for s in glob.glob(A + grp + "/real_" + rest.split("@")[0] + "@*")
               if os.path.exists(s + "/input.npy") and open(s + "/model_path.txt").read().strip() == model][0]
        y = open(sib + "/build.yaml").read()
        fps = rest.split("@")[1]
        y = re.sub(r"target_fps: \d+", "target_fps: " + fps, y)
        open(d + "/build.yaml", "w").write(y)
        for f in ("input.npy", "expected_output.npy"):
            shutil.copy2(sib + "/" + f, d)
        old = "none (vectors and build.yaml from " + sib + ")"
    open(d + "/old.txt", "w").write(old + "\n")
    L.append(d)
open(A + "x46/real.txt", "w").write("\n".join(L) + "\n")
print(len(L), "designs"); print("\n".join(os.path.basename(x) + "  <- " + open(x + "/old.txt").read().strip() for x in L))
