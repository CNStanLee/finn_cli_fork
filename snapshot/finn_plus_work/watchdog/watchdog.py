# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Watchdog for the long FINN builds: prints one line per event and exits, so that the agent that started it in
the background is notified and can act. Start it again after handling the events; state.json keeps what was
already reported and the progress timers.

Jobs are listed in jobs.json next to this file (re-read every poll): [{"name", "dir", "unit"}, ...]. A job whose
directory holds void.txt, or that has not started (no console.log), is skipped.

Events:
  DONE      result.txt appeared (exit code and seconds)
  DIED      the systemd scope is gone but there is no result.txt
  STALL     no progress for STALL_MIN minutes: no file under the build directory changed and the cycle counter of
            its node-connected simulation (shared-memory channels of the scope's processes) did not advance
  DEADLOCK  the ready/valid flags of all channels of a node-connected simulation stay the same for 20 polls
  SIMSLOW   a node-connected simulation runs below SIM_MIN_RATE cycles/s for two polls in a row (lock-step layer
            simulations sharing cores with Vivado crawl: they yield on every wait)
  CONTEND   layer simulations and Vivado processes are allowed on the same cores
  MEM       a scope's anonymous memory (memory.stat anon, without the reclaimable page cache) exceeds 90% of its MemoryMax
  LOWMEM    MemAvailable of the whole machine below 4 GiB (the sum over all scopes, also of other sessions)
  DISK      /mnt/data6 below 30 GB or / below 5 GB free
  SIZED     a build finished FIFO sizing while other scopes were moved off its cores (restore the affinity)
  HEARTBEAT every HEARTBEAT_H hours with nothing else to report, to refresh the progress page
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
STATE = HERE / "state.json"
CG = Path("/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice")
POLL_S = 60
STALL_MIN = 90
SIM_MIN_RATE = 100
HEARTBEAT_H = 3
COUNTER_OFFSET = 648  # request_write_idx of InterprocessCommunicationChannel in the finn_sim_* segments
FLAG_OFFSETS = (392, 456, 520, 584)  # data of request slots 0/1 (ready) and response slots 0/1 (valid)
DEADLOCK_POLLS = 20  # the flags of all channels unchanged at this many polls in a row while the clock runs


def now():
    return time.time()


def stamp():
    return time.strftime("%m-%d %H:%M")


def full_unit(unit):
    """jobs.json names a scope without its suffix; a transient service is given as <name>.service."""
    return unit if unit.endswith((".scope", ".service")) else f"{unit}.scope"


def scope_pids(unit):
    f = CG / full_unit(unit) / "cgroup.procs"
    try:
        return [int(x) for x in f.read_text().split()]
    except OSError:
        return []


def unit_active(unit):
    r = subprocess.run(["systemctl", "--user", "is-active", full_unit(unit)], capture_output=True, text=True)
    return r.stdout.strip() == "active"


def sim_state(pids):
    """(cycle counter, ready/valid flags of every channel) of the node-connected simulation run by one of these
    processes, or (None, None). The flags are the request (ready) and response (valid) slots of each channel."""
    names = os.listdir("/dev/shm")
    for pid in pids:
        chans = sorted(n for n in names if n.startswith(f"finn_sim_{pid}_"))
        counter, flags = None, []
        for n in chans:
            try:
                b = open(f"/dev/shm/{n}", "rb").read()
            except OSError:
                continue
            if len(b) < COUNTER_OFFSET + 4:
                continue
            if counter is None:
                counter = struct.unpack_from("<i", b, COUNTER_OFFSET)[0]
            flags.append(bytes(b[i] for i in FLAG_OFFSETS))
        if counter is not None:
            return counter, b"".join(flags)
    return None, None


def files_changed_since(d, minutes):
    r = subprocess.run(["find", str(d), "-newermt", f"-{minutes} minutes", "-print", "-quit"],
                       capture_output=True, text=True)
    return bool(r.stdout.strip())


def affinity(pid):
    try:
        return os.sched_getaffinity(pid)
    except OSError:
        return set()


def comm(pid):
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    reported = set(state.get("reported", []))
    progress = state.get("progress", {})  # name -> {"t": last progress time, "counter": c, "slow": n}
    t_start = now()
    last_beat = state.get("last_beat", t_start)
    while True:
        events = []
        jobs = json.loads((HERE / "jobs.json").read_text())
        sims, vivados = [], []
        for j in jobs:
            name, d, unit = j["name"], Path(j["dir"]), j["unit"]
            if (d / "void.txt").exists() or not (d / "console.log").exists():
                continue
            res = d / "result.txt"
            if res.exists() and res.stat().st_mtime >= (d / "console.log").stat().st_mtime:
                key = f"DONE {name} {res.stat().st_mtime:.0f}"
                if key not in reported:
                    code, secs = (res.read_text().split() + ["?", "0"])[:2]
                    events.append(f"DONE {name}: exit {code}, {int(secs) / 3600:.1f} h")
                    reported.add(key)
                continue
            pids = scope_pids(unit)
            if not unit_active(unit):
                if f"DIED {name}" not in reported:
                    events.append(f"DIED {name}: scope {unit} is not active and there is no result.txt")
                    reported.add(f"DIED {name}")
                continue
            reported.discard(f"DIED {name}")
            p = progress.setdefault(name, {"t": now(), "counter": None, "slow": 0})
            moved = False
            c, flags = sim_state(pids)
            if c is not None:
                flags = flags.hex()
                p["same"] = p.get("same", 0) + 1 if flags == p.get("flags") else 0
                p["flags"] = flags
                if p["same"] == DEADLOCK_POLLS and f"DEADLOCK {name}" not in reported:
                    events.append(f"DEADLOCK {name}: the ready/valid flags of every channel have not changed in "
                                  f"{DEADLOCK_POLLS} polls while the simulation clock runs")
                    reported.add(f"DEADLOCK {name}")
                if p["counter"] is not None and c != p["counter"]:
                    rate = ((c - p["counter"]) % 2**32) / max(now() - p.get("tc", now() - POLL_S), 1)
                    moved = True
                    p["slow"] = p["slow"] + 1 if rate < SIM_MIN_RATE else 0
                    if p["slow"] == 2:
                        events.append(f"SIMSLOW {name}: node-connected simulation at {rate:.0f} cycles/s")
                p["counter"], p["tc"] = c, now()
                sims += [q for q in pids if comm(q) == "LayerSimulation"]
            else:
                p["counter"], p["slow"], p["same"], p["flags"] = None, 0, 0, None
            try:  # frozen on purpose by paper_builds/sim_priority.sh while another build simulates: not a stall
                frozen = (CG / full_unit(unit) / "cgroup.freeze").read_text().strip() == "1"
            except OSError:
                frozen = False
            if not frozen:
                vivados += [q for q in pids if comm(q) == "vivado"]
            if moved or frozen or files_changed_since(d, 10):
                p["t"] = now()
                reported.discard(f"STALL {name}")
            elif now() - p["t"] > STALL_MIN * 60 and f"STALL {name}" not in reported:
                events.append(f"STALL {name}: no file under {d} changed and no simulation progress for "
                              f"{(now() - p['t']) / 60:.0f} min")
                reported.add(f"STALL {name}")
            try:
                stat = (CG / full_unit(unit) / "memory.stat").read_text().split()
                cur = int(stat[stat.index("anon") + 1])
                mx = (CG / full_unit(unit) / "memory.max").read_text().strip()
                if mx != "max":
                    frac = cur / int(mx)
                    if frac > 0.9 and f"MEM {name}" not in reported:
                        events.append(f"MEM {name}: anon {cur / 2**30:.1f} of {int(mx) / 2**30:.0f} GiB")
                        reported.add(f"MEM {name}")
                    elif frac < 0.8:
                        reported.discard(f"MEM {name}")
            except (OSError, ValueError):
                pass
            log = d / "output" / "build_dataflow.log"
            if j.get("pinned") and log.exists() and f"SIZED {name}" not in reported:
                if "FIFO sizing for the current model done" in log.read_text(errors="replace"):
                    events.append(f"SIZED {name}: FIFO sizing done, restore the affinity of {j['pinned']}")
                    reported.add(f"SIZED {name}")
        sim_cores = set().union(*[affinity(q) for q in sims]) if sims else set()
        viv_cores = set().union(*[affinity(q) for q in vivados]) if vivados else set()
        if sim_cores & viv_cores:
            if "CONTEND" not in reported:
                events.append(f"CONTEND: layer simulations and Vivado share cores {sorted(sim_cores & viv_cores)}")
                reported.add("CONTEND")
        else:
            reported.discard("CONTEND")
        for path, low in (("/mnt/data6", 30), ("/", 5)):
            free = shutil.disk_usage(path).free / 2**30
            if free < low and f"DISK {path}" not in reported:
                events.append(f"DISK {path}: {free:.0f} GiB free")
                reported.add(f"DISK {path}")
            elif free > low * 1.3:
                reported.discard(f"DISK {path}")
        avail = int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 2**20
        if avail < 4 and "LOWMEM" not in reported:
            events.append(f"LOWMEM: {avail:.1f} GiB available on the machine")
            reported.add("LOWMEM")
        elif avail > 8:
            reported.discard("LOWMEM")
        if not events and now() - last_beat > HEARTBEAT_H * 3600:
            events.append("HEARTBEAT: nothing went wrong in the last hours; refresh the progress page")
        if events:
            last_beat = now()
        STATE.write_text(json.dumps({"reported": sorted(reported), "progress": progress, "last_beat": last_beat},
                                    indent=1))
        if events:
            for e in events:
                print(f"[{stamp()}] {e}", flush=True)
            sys.exit(0)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
