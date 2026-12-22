# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): increase of the training loss when a single layer of the dense ResNet-18 is pruned to 1:M without any training, next to the second-order estimate of sens.json.
Checks the ranking of the layers that the Hessian gives.  usage: layer_loss.py [images] [threads] -> layer_loss.json"""
import json, sys, time
import numpy as np, onnx, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/data6/finn_plus_work/accuracy"); sys.path.insert(0, "/mnt/data6/finn_plus_work/worktrees/x9-fused/src")
from nm_finetune import OnnxNet, load, norm
from finn.util.lane_nm import lane_nm_mask
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
L = json.load(open("/mnt/data6/finn_plus_work/ablation/x62/sens.json")); net = OnnxNet(onnx.load("/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx")).eval()
x, y = load("train"); i = torch.randperm(len(x), generator=torch.Generator().manual_seed(1))[:n]; x, y = norm(x[i]), y[i]
def ce():
    with torch.no_grad(): return float(sum(F.cross_entropy(net(x[j:j + 250]), y[j:j + 250], reduction="sum") for j in range(0, n, 250)) / n)
t = time.time(); base = ce(); print(f"dense {base:.4f}, {time.time() - t:.1f} s", flush=True); out = {"base": base, "n": n}
for l in L:
    p = net.params[net.key[l["name"]]]; w = p.data.clone(); S = 12 if w.shape[2] == 3 else 8; r = {}
    for m in (2, 4, 8, 16):
        if str(m) not in l["sens"]: continue
        p.data = w * torch.tensor(lane_nm_mask(w.numpy(), 1, m, S), dtype=w.dtype); r[m] = ce() - base
    p.data = w; out[l["name"]] = r; json.dump(out, open("/mnt/data6/finn_plus_work/ablation/x62/layer_loss.json", "w"), indent=1)
    print(f"{l['name'][7:-7]:24s} stage {l['stage'] + 1}  loss +" + " ".join(f"{r.get(m, float('nan')):7.4f}" for m in (2, 4, 8, 16)) + "   second order " + " ".join(f"{l['sens'].get(str(m), float('nan')):7.4f}" for m in (2, 4, 8, 16)), flush=True)
