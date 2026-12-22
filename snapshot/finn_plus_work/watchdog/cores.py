# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Affinity of all threads of units of mine.  usage: cores.py <unit> <core list, e.g. 14-19> [spread]   spread: the layer simulations of the unit are pinned one by one to the cores in turn, in the order of their start"""
import os, subprocess, sys
def cores(s):
    r = []
    for p in s.split(","): a, _, b = p.partition("-"); r += range(int(a), int(b or a) + 1)
    return r
def pids(unit):
    g = subprocess.run(["systemctl", "--user", "show", unit + ".service", "-p", "ControlGroup", "--value"], capture_output=True, text=True).stdout.strip()
    return [int(x) for x in open(f"/sys/fs/cgroup{g}/cgroup.procs").read().split()] if g else []
def put(pid, c):
    n = 0
    try: tids = os.listdir(f"/proc/{pid}/task")
    except OSError: return 0
    for t in tids:
        try:
            if os.sched_getaffinity(int(t)) != set(c): os.sched_setaffinity(int(t), c); n += 1
        except OSError: pass
    return n
def comm(p):
    try: return open(f"/proc/{p}/comm").read().strip()
    except OSError: return ""
def assign(unit, c, spread=False):
    assert min(c) >= 6 and max(c) <= 19, "cores 0-5 stay free for the user"
    P = pids(unit); sims = sorted(p for p in P if comm(p) == "LayerSimulation"); n = 0
    for p in P:
        if spread and p in sims: continue
        n += put(p, c)
    if spread:
        for k, p in enumerate(sims): n += put(p, [c[k % len(c)]])
    return len(P), len(sims), n
if __name__ == "__main__": print(sys.argv[1], assign(sys.argv[1], cores(sys.argv[2]), "spread" in sys.argv[3:]))
