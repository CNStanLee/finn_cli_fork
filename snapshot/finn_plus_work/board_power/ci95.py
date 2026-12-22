#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""95% confidence intervals of the measured design power on the ZCU104 (2026-12-22): the design minus its null, three rounds each, Welch."""
import glob, math, os, re, sys
R = "/mnt/data6/finn_plus_work/board_power/zcu104/results"
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
def rounds(p):
    o = []
    for l in open(p, errors="replace"):
        if l.startswith("ROUND,"):
            q = l.strip().split(","); o.append((float(q[2]), float(q[3]), float(q[4])))
    return o  # idle, clock only, active
def stat(v): m = sum(v) / len(v); return m, sum((x - m) ** 2 for x in v) / (len(v) - 1), len(v)
def t95(nu):
    a = math.floor(nu); a = max(1, min(10, a)); return T[a]
def welch(a, b):
    ma, va, na = stat(a); mb, vb, nb = stat(b); se2 = va / na + vb / nb
    if se2 == 0: return ma - mb, 0., 0
    nu = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)); return ma - mb, t95(nu) * math.sqrt(se2), nu
logs = sorted(p for p in glob.glob(f"{R}/**/*.log", recursive=True) if re.search(r"_\d{8}T\d{6}Z\.log$", p) and "xsct" not in p)
by = {}
for p in logs:
    n = re.sub(r"_\d{8}T\d{6}Z\.log$", "", os.path.basename(p)); by.setdefault(n, []).append(p)
for n in sorted(by):
    if n.endswith("_null"): continue
    for p in by[n]:
        r = rounds(p); z = [q for q in by.get(n + "_null", [])]
        if len(r) < 2 or not z: print(f"{n:22s} rounds {len(r)} null {len(z)}"); continue
        q = rounds(z[-1]); d = [a - i for i, c, a in r]; e = [a - i for i, c, a in q]
        m, h, nu = welch(d, e); mc, hc, _ = welch([c - i for i, c, a in r], [c - i for i, c, a in q])
        print(f"{n:22s} {os.path.basename(p)[-20:-4]}  design {m:8.1f} mW  95% CI ±{h:6.2f} ({100*h/m:5.2f}%)  spread of rounds {max(d)-min(d):5.1f}  clock {mc:7.1f} ±{hc:.1f}  rounds {len(d)}/{len(e)}")
