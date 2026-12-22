# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""How far the front halves of the ResNet-18 builds are: node simulations that exist and the time of the newest ones.  usage: front_progress.py"""
import glob, os, re, time
B = "/mnt/data6/finn_plus_work/paper_builds/"
for d in ("r18_adj_12k", "r18_reorder_lr_8k", "r18_reorder_500", "r18_px12k_12k", "r18_px500_500"):
    t = B + d + "/FINN_TMP/"
    if not os.path.isdir(t): print(f"{d:20s} not begun"); continue
    n = os.listdir(t); ip = [x for x in n if x.startswith("code_gen_ipgen_")]; pre = {}
    for x in n: k = re.sub(r"_[a-z0-9_]{8}$", "", x); k = re.sub(r"_\d+$", "", k); pre[k] = pre.get(k, 0) + 1
    sim = [x for x in n if "sim" in x.lower()]; tm = sorted(os.path.getmtime(t + x) for x in sim)
    print(f"{d:20s} folders {len(n):5d}, simulations {len(sim):4d}, newest {time.strftime('%H:%M', time.localtime(tm[-1])) if tm else '-'}, in the last hour {sum(x > time.time() - 3600 for x in tm)}", {k: v for k, v in sorted(pre.items(), key=lambda q: -q[1])[:4]})
