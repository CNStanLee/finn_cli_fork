# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""guard5.py, 2026-12-22: takes the place of mem_guard2.sh and of sim_priority*.sh.
Memory: below LOW GB available a ResNet-18 build of mine is frozen while it holds little memory (below 3 GB at once), above HIGH GB it goes on; first in the list = last frozen, first thawed.
Cores: while a ResNet-18 build is in its node-connected simulation (130 to 180 processes that wait for each other every cycle: 43 cycles/s when they share cores with Vivado, 1,100 with eight cores of
their own), it gets the cores 6-13, pinned one by one, and all other units of mine 14-19; without such a simulation all of them have 6-19.  If two builds simulate, the shorter one goes first and the other is frozen.
Only the units named here are touched.  On SIGTERM everything is thawed and gets 6-19 back.  Log: guard5.log.   usage: guard5.py"""
import os, signal, subprocess, sys, time
sys.path.insert(0, "/mnt/data6/finn_plus_work/watchdog"); import cores as C
LOW, HIGH = 7, 12
BUILDS = ["r18-adj12", "r18-px12", "r18-re500", "r18-px5", "r18-lr8"]  # priority for memory, as mem_guard2.sh had it
SHORT = ["r18-adj12", "r18-px12", "r18-lr8", "r18-re500", "r18-px5"]   # simulations with few cycles first
OTHER = ["x63-real", "x64-dsp", "x63-last", "x63-third", "r18-steady", "r18-rtl-q4", "acc-q18"]
SIM, REST, ALL = C.cores("6-13"), C.cores("14-19"), C.cores("6-19")
LOG = "/mnt/data6/finn_plus_work/watchdog/guard5.log"; mem, sim = set(), set()
def say(t): open(LOG, "a").write(time.strftime("%F %T ") + t + "\n")
def prop(u, k): return subprocess.run(["systemctl", "--user", "show", u + ".service", "-p", k, "--value"], capture_output=True, text=True).stdout.strip()
def active(u): return prop(u, "ActiveState") in ("active", "activating")
def frozen(u): return prop(u, "FreezerState") == "frozen"
def act(u, what): subprocess.run(["systemctl", "--user", what, u + ".service"], capture_output=True)
def avail(): return int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) // 2**20
def used(u): v = prop(u, "MemoryCurrent"); return int(v) / 2**30 if v.isdigit() else 0
def stop(*_):
    for u in mem | sim: act(u, "thaw")
    for u in BUILDS + OTHER:
        try: C.assign(u, ALL)
        except Exception: pass
    say(f"end, thawed {sorted(mem | sim)}"); sys.exit(0)
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop); say("start"); last = 0.0; tick = 0; leader = None
while True:
    a = avail(); now = time.time()
    if a < LOW:
        for u in reversed(BUILDS):
            if u in mem or u in sim or not active(u): continue
            m = used(u)
            if m < 3 or a < 3: act(u, "freeze"); mem.add(u); last = now; say(f"{a} GB available, froze {u} at {m:.1f} GB"); break
    elif a > HIGH and now - last > 45:
        for u in BUILDS:
            if u in mem:
                mem.discard(u); last = now
                if u not in sim: act(u, "thaw")
                say(f"{a} GB available, {u} may go on"); break
    if tick % 5 == 0:
        n = {}
        for u in SHORT:
            try: n[u] = 0 if u in mem else sum(C.comm(p) == "LayerSimulation" for p in C.pids(u))
            except OSError: n[u] = 0
        run = [u for u in SHORT if n[u] >= 60]; new = run[0] if run else None
        if new != leader: say(f"simulation: {new} with {n.get(new, 0)} processes, waiting {run[1:]}"); leader = new
        for u in SHORT:
            if u in run[1:] and u not in sim: act(u, "freeze"); sim.add(u); say(f"{u} waits for the simulation of {leader}")
            if u in sim and u not in run[1:]:
                sim.discard(u)
                if u not in mem: act(u, "thaw")
                say(f"{u} goes on")
        for u in BUILDS + OTHER:
            try:
                if u == leader: C.assign(u, SIM, True)
                elif u not in run: C.assign(u, REST if leader else ALL)
            except Exception: pass
    tick += 1; time.sleep(2)
