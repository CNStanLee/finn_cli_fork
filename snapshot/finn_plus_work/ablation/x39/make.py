"""X39 (2026-12-17): the estimates of X34 and X35 again with the corrected price of sparse foldings (tree x39), to find the designs that change.
For every placed or queued design: the same build.yaml, stopped after the estimates."""
import os, re
B = "/mnt/data6/finn_plus_work/ablation/"
src = []
for f in ("x34/real_all.txt", "x35/real.txt", "x35/real_c.txt", "x35/est_c.txt"):
    for l in open(B + f):
        d = l.strip()
        if d and d not in src: src.append(d)
out, seen = [], set()
for d in src:
    x = d.split("/ablation/")[1].split("/")[0]; name = re.sub("^(real|est)_", "", os.path.basename(d)); k = f"{x}_{name}"
    if k in seen or not os.path.exists(d + "/build.yaml"): continue
    seen.add(k); t = B + "x39/est_" + k; os.makedirs(t, exist_ok=True); y = open(d + "/build.yaml").read()
    y = re.sub(r"(?m)^stop_step:.*$", "stop_step: step_generate_estimate_reports", y); y = re.sub(r"(?m)^save_intermediate_models:.*$", "save_intermediate_models: false", y)
    y = re.sub(r"(?ms)^generate_outputs:\n(- .*?\n)+", "generate_outputs:\n- estimate_reports\n", y); y = re.sub(r"(?ms)^verify_steps:\n(- .*?\n)+", "", y); y = re.sub(r"(?m)^verify_.*\n", "", y)
    open(t + "/build.yaml", "w").write(y); open(t + "/model_path.txt", "w").write(open(d + "/model_path.txt").read()); open(t + "/old.txt", "w").write(d + "\n"); out.append(t)
open(B + "x39/est.txt", "w").write("\n".join(out) + "\n"); print(len(out))
