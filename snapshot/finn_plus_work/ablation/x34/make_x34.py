"""X34 (2026-12-17): the choice of the execution forms and all its designs on one tree, run/x34-final (weight and threshold memories as synthesis builds them, calibrated LUTs)."""
import os, re, shutil
A = "/mnt/data6/finn_plus_work/ablation/"
X = A + "x34/"
os.makedirs(X, exist_ok=True)
DA = ("enable_da_mvau", "da_mvau_unroll", "fuse_unrolled_layers", "da_mvau_unroll_fused")


def folder(name, src, change=lambda s: s):
    d = X + name
    if not os.path.exists(d):
        os.makedirs(d)
        for f in ("build.yaml", "model_path.txt", "input.npy", "expected_output.npy"):
            if os.path.exists(src + "/" + f):
                shutil.copy2(src + "/" + f, d)
        s = change(open(d + "/build.yaml").read())
        open(d + "/build.yaml", "w").write(s)
    return d


def mode(m, f):
    def change(s):
        s = re.sub(r"(?m)^target_fps: .*", f"target_fps: {f}", s)
        s = "".join(x for x in s.splitlines(True) if x.split(":")[0] not in DA)
        if m != "nm":
            s = s.rstrip("\n") + "\nenable_da_mvau: true\nda_mvau_unroll: true\nfuse_unrolled_layers: true\n" + ("da_mvau_unroll_fused: false\n" if m == "single" else "")
        return s
    return change


est = []
for e in open(A + "x33/r18.txt").read().split():
    n = os.path.basename(e)
    if n.split("@")[1] in ("12000", "8000"):
        est.append(folder(n, A + "x33/" + n))
for e in open(A + "x33/est.txt").read().split():
    est.append(folder(os.path.basename(e), e))
open(X + "est.txt", "w").write("\n".join(est) + "\n")
base = {"UNSW_1of4": A + "x25/real_segment_UNSW_1of4@2000000", "L_d1w8g_a4_s90": A + "x24/real_segment_L_d1w8g_a4_s90@2000000",
        "d2w8_a4_s85_i8": A + "x24/real_segment_d2w8_a4_s85_i8@5000000", "u4_a4_s95_i7": A + "x24/real_segment_u4_a4_s95_i7@2000000"}
points = [("L_d1w8g_a4_s90", 2000000), ("UNSW_1of4", 500000), ("d2w8_a4_s85_i8", 5000000), ("L_d1w8g_a4_s90", 200000), ("UNSW_1of4", 2000000), ("d2w8_a4_s85_i8", 10000000),
          ("UNSW_1of4", 100000), ("UNSW_1of4", 1000000), ("UNSW_1of4", 5000000), ("u4_a4_s95_i7", 2000000), ("d2w8_a4_s85_i8", 2000000)]
real = [folder(f"real_{m}_{n}@{f}", base[n], mode(m, f)) for n, f in points for m in ("segment", "nm", "single")]
open(X + "real_all.txt", "w").write("\n".join(real) + "\n")
print(len(est), "estimates,", len(real), "designs before equal ones are left out")

open(X + "distinct.py", "w").write('''"""Leave out designs whose estimate is the same as that of another mode at the same point; same.txt says which."""
import json, os
X = "/mnt/data6/finn_plus_work/ablation/x34/"
seen, keep, same = {}, [], []
for d in open(X + "real_all.txt").read().split():
    n = os.path.basename(d); e = X + n.replace("real_", "est_")
    m, rest = n[5:].split("_", 1)
    sig = open(e + "/output/report/estimate_layer_resources.json").read() + open(e + "/output/report/estimate_layer_cycles.json").read()
    net = rest.split("@")[0]
    if (net, sig) in seen: same.append(f"{n} = {seen[net, sig]}")
    else: seen[net, sig] = n; keep.append(d)
open(X + "real.txt", "w").write("\\n".join(keep) + "\\n"); open(X + "same.txt", "w").write("\\n".join(same) + "\\n")
print(len(keep), "designs to build,", len(same), "equal to another one")
''')
open(X + "run_x34.sh", "w").write("""#!/bin/bash
# X34 (2026-12-17): all choices (N:M only, per layer, per run of layers) and their distinct designs through place and route with the RTL check, on tree run/x34-final.
# Replaces the designs of X13 (N:M only), X17, X24 and X25 in the paper, so that every number comes from the same code.
# usage: systemd-run --user --unit=x9-final34 --collect -q -p MemoryMax=20G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
B=/mnt/data6/finn_plus_work; cd $B/ablation/x34; echo "start $(date "+%F %T")" >> run.log
xargs -P 3 -I{} $B/paper_builds/run_build.sh {} $B/worktrees/x34 < est.txt >> run.log 2>&1
echo "estimates done $(date "+%F %T")" >> run.log
python3 distinct.py >> run.log 2>&1 || exit 1
export FINN_WORKERS=2 B
one() { $B/paper_builds/run_build.sh $1 $B/worktrees/x34; d=$1/output/verification_output; echo "$(basename $1): check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one
xargs -P 3 -I{} $B/scratch/memgate.sh 15 bash -c 'one {}' < real.txt >> run.log 2>&1
echo "done $(date "+%F %T")" >> run.log
""")
os.chmod(X + "run_x34.sh", 0o755)
s = open(A + "x33/show.py").read().replace('"x33/', '"x34/').replace("x33/r18.txt", "x34/est.txt").replace(' + open(A + "x34/est.txt").read().split()', "")
open(X + "show.py", "w").write(s)
