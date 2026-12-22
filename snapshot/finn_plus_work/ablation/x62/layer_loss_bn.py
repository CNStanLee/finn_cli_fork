# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X62 (2026-12-22): as layer_loss.py on the GPU, but with the batch-norm statistics estimated again after a layer is pruned, since the first steps of any fine-tuning do that much:
rise of the training loss of the dense ResNet-18 when one layer alone is pruned to 1:M.  usage: layer_loss_bn.py [images] -> layer_loss_bn.json"""
import json, sys, time
import onnx, torch, torch.nn.functional as F
sys.path.insert(0, "/mnt/data6/finn_plus_work/accuracy"); sys.path.insert(0, "/mnt/data6/finn_plus_work/worktrees/x9-fused/src")
from nm_finetune import OnnxNet, load, norm
from finn.util.lane_nm import lane_nm_mask
torch.cuda.set_per_process_memory_fraction(.14)  # runs beside a training of mine, inside its slot of the GPU lock
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10000; dev = "cuda"
L = json.load(open("/mnt/data6/finn_plus_work/ablation/x62/sens.json")); net = OnnxNet(onnx.load("/mnt/data6/prj/finn_cli_fork/models/resnet18/resnet18_w3a3_cifar100.onnx")).to(dev)
x, y = load("train"); i = torch.randperm(len(x), generator=torch.Generator().manual_seed(1)); xb, x, y = x[i[n:n + 5000]].to(dev), x[i[:n]].to(dev), y[i[:n]].to(dev); xb, x = norm(xb), norm(x)
keep = {k: v.clone() for k, v in net.named_buffers()}
def ce(cal):
    with torch.no_grad():
        for k, v in net.named_buffers(): v.copy_(keep[k])
        if cal:
            net.train()
            for _ in range(1):
                for j in range(0, len(xb), 100): net(xb[j:j + 100])
        net.eval(); s = c = 0
        for j in range(0, n, 100): z = net(x[j:j + 100]); s += float(F.cross_entropy(z, y[j:j + 100], reduction="sum")); c += int((z.argmax(1) == y[j:j + 100]).sum())
        return s / n, c / n
t = time.time(); b0, b1 = ce(False), ce(True); print(f"dense: loss {b0[0]:.4f}, train accuracy {b0[1]:.4f}; with batch norm estimated again {b1[0]:.4f} {b1[1]:.4f}, {time.time() - t:.1f} s", flush=True); out = {"base": b1[0], "base_eval": b0[0], "n": n}
for l in L:
    p = net.params[net.key[l["name"]]]; w = p.data.clone(); S = 12 if w.shape[2] == 3 else 8; r = {}
    for m in (2, 4, 8, 16):
        if str(m) not in l["sens"]: continue
        p.data = w * torch.tensor(lane_nm_mask(w.cpu().numpy(), 1, m, S), dtype=w.dtype, device=dev); r[m] = ce(True)[0] - b1[0]
    p.data = w; out[l["name"]] = r; json.dump(out, open("/mnt/data6/finn_plus_work/ablation/x62/layer_loss_bn.json", "w"), indent=1)
    print(f"{l['name'][7:-7]:24s} stage {l['stage'] + 1}  loss +" + " ".join(f"{r.get(m, float('nan')):8.5f}" for m in (2, 4, 8, 16)) + "   second order " + " ".join(f"{l['sens'].get(str(m), float('nan')):7.4f}" for m in (2, 4, 8, 16)) + f"  {time.time() - t:.0f} s", flush=True)
