# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Power of the ResNet-18 designs on the U55C from the logs of the paired round (2026-12-22): every design is followed by a null run at about the same temperature.
usage: python3 -I pairs.py <results folder> <list of runs>; the window of a phase is cut by 2 s at both ends, all numbers from the CSV of the card and the PHASE stamps of the log"""
import re, sys, json
from statistics import mean, stdev
R, runs = sys.argv[1], [l.strip().split("/")[-1] for l in open(sys.argv[2]) if l.strip()]
def load(b):
    ph = {m[1]: float(m[2]) for m in (re.match(r"PHASE,(\w+),t=([\d.]+)", l) for l in open(f"{R}/{b}.log")) if m}
    txt = open(f"{R}/{b}.log").read(); rows = []
    for l in open(f"{R}/{b}.csv").read().split()[1:]:
        q = l.split(",")
        try: rows.append([float(x) for x in q[:3]])
        except ValueError: pass
    def win(a, z, cut=2.0):
        v = [r for r in rows if ph[a] + cut <= r[0] < ph[z] - cut]; return dict(n=len(v), w=mean(r[1] for r in v), sd=stdev(r[1] for r in v), t=mean(r[2] for r in v), tmax=max(r[2] for r in v))
    fps = [float(x) for x in re.findall(r"= ([\d.]+) frames/s", txt)]
    return dict(name=re.sub(r"_2026.*", "", b), idle=win("LOADED", "ACT_START"), act=win("ACT_START", "ACT_END"), fps=(min(fps), max(fps)) if fps else None, ok=re.findall(r"(MISMATCHES=\d+|RESULT=\w+)", txt), rows=rows, ph=ph)
D = [load(b) for b in runs]
for d in D: print(f"{d['name']:12s} idle {d['idle']['w']:.3f} W at {d['idle']['t']:.1f} C ({d['idle']['n']}) | active {d['act']['w']:.3f} W at {d['act']['t']:.1f} C, max {d['act']['tmax']:.0f} ({d['act']['n']}) | {d['fps']} {d['ok']}")
N = [d for d in D if d["name"] == "r18_null"]; pts = [(p["t"], p["w"]) for d in N for p in (d["idle"],)]; ap = [(d["act"]["t"], d["act"]["w"]) for d in N]
def fit(p):
    mx, my = mean(a for a, _ in p), mean(b for _, b in p); s = sum((a - mx) * (b - my) for a, b in p) / sum((a - mx) ** 2 for a, _ in p); return s, my - s * mx
si, bi = fit(pts); sa, ba = fit(ap); print(f"null: idle {si:.3f} W/C, active {sa:.3f} W/C over {min(a for a, _ in ap):.1f} to {max(a for a, _ in ap):.1f} C")
out = {}
for d, z in zip(D, D[1:]):
    if d["name"] == "r18_null" or z["name"] != "r18_null": continue
    dt = d["act"]["t"] - z["act"]["t"]; raw = d["act"]["w"] - z["act"]["w"]; corr = raw - sa * dt
    idle = d["idle"]["w"] - (si * d["idle"]["t"] + bi); f = d["fps"][1]
    out[d["name"]] = dict(raw=raw, corr=corr, dt=dt, idle=idle, load=corr - idle, fps=d["fps"], mj=1e3 * corr / f)
    print(f"{d['name']:12s} minus null behind it {raw:.3f} W, dT {dt:+.1f} C, at the same temperature {corr:.3f} W; loaded idle above null {idle:.3f} W (clock and leakage), added under load {corr - idle:.3f} W; {1e3 * raw / f:.3f} / {1e3 * corr / f:.3f} mJ per image")
json.dump(out, open("/mnt/data6/finn_plus_work/board_power/u55c/pairs.json", "w"), indent=1)
