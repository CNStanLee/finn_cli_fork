# Copyright (C) 2026, Changhong Li
"""frame intervals of the running and finished ten-frame simulations"""
import glob, re
H = "/mnt/data6/finn_plus_work/paper_builds/check_rtl/"
for f in sorted(glob.glob(H + "steady_r18*/out.txt") + glob.glob(H + "*.steady.out.txt")):
    o, i = [], []
    for l in open(f):
        p = l.split()
        if len(p) < 2: continue
        (i if p[0] == "IN" else o).append(int(p[2] if p[0] == "IN" else p[1]))
    e = o[99::100]; n = re.search(r"(?:steady_|check_rtl/)(r18\w+)", f)[1]
    print(n, "frames out", len(e), "last", o[-1] if o else None, "| out intervals", [b - a for a, b in zip(e, e[1:])], "| in intervals", [b - a for a, b in zip(i, i[1:])], "| latency", e[0] - i[0] if e else None)
