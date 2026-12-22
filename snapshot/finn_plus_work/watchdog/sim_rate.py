# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cycles per second of the node-connected simulations that run now.  usage: sim_rate.py [seconds]"""
import json, sys, time
sys.path.insert(0, "/mnt/data6/finn_plus_work/watchdog"); import watchdog as w
s = float(sys.argv[1]) if len(sys.argv) > 1 else 20; J = json.load(open("/mnt/data6/finn_plus_work/watchdog/jobs.json")); a = {}
for j in J:
    c, _ = w.sim_state(w.scope_pids(j["unit"]))
    if c is not None: a[j["name"]] = (c, time.time(), j["unit"])
time.sleep(s)
for n, (c, t, u) in a.items():
    d, _ = w.sim_state(w.scope_pids(u))
    print(n, "gone" if d is None else f"cycle {d:,}, {(d - c) / (time.time() - t):.0f} cycles/s")
if not a: print("no simulation")
