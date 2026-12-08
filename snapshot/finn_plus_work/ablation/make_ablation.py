"""Write build configurations for an ablation of the sparse implementation styles.

Every variant builds the same network for the same target_fps (standalone thresholds, the
part and clock of the baseline) and only differs in the options that choose how layers with
sparse weights are implemented.

usage: make_ablation.py <network> <target_fps> <out dir> <estimate|synth> [variant,...]
"""
import shutil
import sys
from pathlib import Path

import yaml

BASE = Path("/mnt/data6/finn_plus_work/baselines/synth")
VARIANTS = {
    # the dense FINN+ flow
    "dense": {},
    # sparse RTL MVU, rows in their order
    "sparse": {"enable_sparse_mvau": True, "sparse_mvau_regroup": False},
    # sparse RTL MVU with regrouped rows
    "sparse_regroup": {"enable_sparse_mvau": True, "sparse_mvau_regroup": True},
    # DA core for the layers that the folding unrolls (upstream option)
    "da": {"enable_da_mvau": True},
    # DA core, also for folded layers whose adder graph is smaller
    "da_unroll": {"enable_da_mvau": True, "da_mvau_unroll": True},
    # everything: sparse RTL MVU with regrouped rows, DA core where it is smaller
    "hybrid": {"enable_sparse_mvau": True, "enable_da_mvau": True, "da_mvau_unroll": True},
}
network, fps, out, level = sys.argv[1], int(float(sys.argv[2])), Path(sys.argv[3]), sys.argv[4]
names = sys.argv[5].split(",") if len(sys.argv) > 5 else list(VARIANTS)
template = BASE / network / "dense"
cfg = yaml.safe_load((template / "build.yaml").read_text())
cfg["target_fps"] = fps
for key in ("enable_sparse_mvau", "sparse_mvau_regroup", "enable_da_mvau", "da_mvau_unroll"):
    cfg.pop(key, None)
if level == "estimate":
    cfg["stop_step"] = "step_generate_estimate_reports"
    cfg["generate_outputs"] = ["estimate_reports"]
    cfg.pop("verify_steps", None)
    cfg.pop("verify_nodewise_report", None)
for name in names:
    d = out / f"{network}@{fps}" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "build.yaml").write_text(yaml.safe_dump(dict(cfg, **VARIANTS[name]), sort_keys=False))
    for f in ("model_path.txt", "input.npy", "expected_output.npy"):
        shutil.copy(template / f, d / f)
print(f"{network}@{fps}: {', '.join(names)} ({level})")
