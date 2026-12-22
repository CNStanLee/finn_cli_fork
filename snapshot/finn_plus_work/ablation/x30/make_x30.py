"""X30 (2026-12-17): run folders for the choice and the designs with the corrected weight memory model, tree run/x30-memory."""
import os, re, shutil
A = "/mnt/data6/finn_plus_work/ablation/"
X = A + "x30/"
os.makedirs(X, exist_ok=True)
DA = ("enable_da_mvau", "da_mvau_unroll", "fuse_unrolled_layers", "da_mvau_unroll_fused")


def folder(name, src, change=lambda s: s):
    d = X + name
    if os.path.exists(d):
        return d
    os.makedirs(d)
    for f in ("build.yaml", "model_path.txt", "input.npy", "expected_output.npy"):
        if os.path.exists(src + "/" + f):
            shutil.copy2(src + "/" + f, d)
    s = change(open(d + "/build.yaml").read())
    open(d + "/build.yaml", "w").write(s)
    return d


def nm_only(s):
    return "".join(x for x in s.splitlines(True) if x.split(":")[0] not in DA)


def fps(n):
    return lambda s: re.sub(r"(?m)^target_fps: .*", f"target_fps: {n}", re.sub(r"(?m)^save_intermediate_models: .*", "save_intermediate_models: false", s))


est, r18, real = [], [], []
for f in (10000, 100000, 500000, 1000000, 2000000, 3000000, 5000000):
    est.append(folder(f"est_nm_UNSW_1of4@{f}", A + f"x17/est_nm@{f}"))
    est.append(folder(f"est_single_UNSW_1of4@{f}", A + f"x24/est_single_UNSW_1of4@{f}"))
    est.append(folder(f"est_segment_UNSW_1of4@{f}", A + f"x25/est_segment_UNSW_1of4@{f}"))
for n in ("L_d1w8g_a4_s90", "u4_a4_s95_i7", "d2w8_a4_s85_i8"):
    for f in (200000, 2000000, 5000000, 10000000, 20000000, 50000000):
        est.append(folder(f"est_nm_{n}@{f}", A + f"x21/est_nm_{n}@{f}"))
        est.append(folder(f"est_single_{n}@{f}", A + f"x24/est_single_{n}@{f}"))
        est.append(folder(f"est_segment_{n}@{f}", A + f"x24/est_segment_{n}@{f}"))
for f in (12000, 8000, 10000, 4000, 6000):
    r18.append(folder(f"est_mix_r18@{f}", A + "x25/est_r18@12000", fps(f)))
    r18.append(folder(f"est_nm_r18@{f}", A + "x25/est_r18@12000", lambda s, f=f: nm_only(fps(f)(s))))
for f in (5000000, 2000000, 1000000):
    real.append(folder(f"real_nm_UNSW_1of4@{f}", A + "x25/real_segment_UNSW_1of4@2000000", lambda s, f=f: nm_only(re.sub(r"(?m)^target_fps: .*", f"target_fps: {f}", s))))
for f in (10000000, 5000000):
    real.append(folder(f"real_nm_d2w8_a4_s85_i8@{f}", A + f"x24/real_nm_d2w8_a4_s85_i8@{f}"))
for name, rows in (("est.txt", est), ("r18.txt", r18), ("real_a.txt", real)):
    open(X + name, "w").write("\n".join(rows) + "\n")
    print(name, len(rows))

open(X + "run_x30.sh", "w").write("""#!/bin/bash
# X30 (2026-12-17): the choice of the execution forms with the corrected weight memory model (shallow memories are LUTs, their depth is rounded up to a power of two), tree run/x30-memory.
# First the ResNet-18 estimates (they decide the 12k FPS builds), then those of UNSW-NB15 and JSC, then N:M-only designs with shallow memories through place and route with the RTL check.
# usage: systemd-run --user --unit=x9-mem30 --collect -q -p MemoryMax=20G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <this file>
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=1
B=/mnt/data6/finn_plus_work; cd $B/ablation/x30; echo "start $(date "+%F %T")" >> run.log
xargs -P 2 -I{} $B/scratch/memgate.sh 12 $B/paper_builds/run_build.sh {} $B/worktrees/x30 < r18.txt >> run.log 2>&1
echo "ResNet-18 estimates done $(date "+%F %T")" >> run.log
xargs -P 3 -I{} $B/scratch/memgate.sh 8 $B/paper_builds/run_build.sh {} $B/worktrees/x30 < est.txt >> run.log 2>&1
echo "estimates done $(date "+%F %T")" >> run.log
export FINN_WORKERS=2 B
one() { $B/paper_builds/run_build.sh $1 $B/worktrees/x30; d=$1/output/verification_output; echo "$(basename $1): check $(ls $d 2>/dev/null | grep -c SUCCESS) ok, $(ls $d 2>/dev/null | grep -c FAIL) fail"; }
export -f one
xargs -P 2 -I{} $B/scratch/memgate.sh 15 bash -c 'one {}' < real_a.txt >> run.log 2>&1
echo "done $(date "+%F %T")" >> run.log
""")
os.chmod(X + "run_x30.sh", 0o755)

open(X + "show.py", "w").write('''"""Estimates of X30 next to the earlier ones."""
import json, os, re
A = "/mnt/data6/finn_plus_work/ablation/"
def read(d):
    try:
        e = json.load(open(d + "/output/report/estimate_layer_resources.json")); t = e["total"]
        p = json.load(open(d + "/output/report/estimate_network_performance.json"))
    except Exception:
        return None
    f = []
    try: f = [len(v["fused_nodes"]) for v in json.load(open(d + "/output/report/fused_layers.json")).values()]
    except Exception: pass
    return t["LUT"], t["BRAM_18K"], t["DSP"], t["LUT"] + 288 * t["BRAM_18K"] + 4608 * t.get("URAM", 0), round(p["estimated_throughput_fps"]), f or [1 for k in e if "Fused" in k]
for l in open(A + "x30/r18.txt").read().split() + open(A + "x30/est.txt").read().split():
    n = os.path.basename(l); r = read(l)
    if r is None: continue
    m, net, f = re.match(r"est_(\\w+?)_(.*)@(\\d+)", n).groups()
    old = [A + f"x17/est_{m}@{f}", A + f"x25/{n}", A + f"x24/{n}", A + f"x21/{n}", A + f"x25/est_r18@{f}", A + f"x28/{m}@{f}"]
    if net != "UNSW_1of4": old = old[1:]
    if m == "nm" and net == "r18": old = old[-1:]
    if net != "r18": old = old[:-2]
    o = next((read(x) for x in (old if m == "nm" or net != "UNSW_1of4" else old[1:]) if read(x)), None)
    s = lambda r: "-" if r is None else f"LUT {r[0]:8.0f} B18 {r[1]:5.0f} DSP {r[2]:3.0f} eq {r[3]:8.0f} fused {r[5]}"
    print(f"{net:16s} {m:8s} {int(f):9d} | {s(r)} fps {r[4]} | before {s(o)}")
''')
