# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Collect the results of every FINN build under a folder into one table, read from the raw reports.

A build is a folder with build.yaml and output/report/. Per build: target FPS, part, model, exit code and build time
(result.txt), post-route resources and Fmax (ooc_synth_and_timing.json; BRAM18 = 2 x RAMB36 + RAMB18), the simulated
interval and first-frame latency (rtlsim_performance.json), and from them FPS and latency at Fmax and at 200 MHz.

usage: python3 collect_results.py [ROOT ...] [--csv] [--grep TEXT]
       ROOT defaults to /mnt/data6/finn_plus_work; --grep keeps builds whose path contains TEXT.
"""
import csv
import json
import os
import re
import sys

PRUNE = {"FINN_TMP", "intermediate_models", "stitched_ip", "envs", "worktrees", "tex", "__pycache__", ".git",
         "finn-transformers", "radioml-transformer", "site", "site_gpu", "void_1207"}
COLS = ["build", "target_fps", "part", "rc", "build_h", "LUT", "FF", "BRAM18", "URAM", "DSP", "fmax_mhz", "power_w",
        "interval_cyc", "latency_cyc", "fps_at_fmax", "fps_at_200", "latency_us_at_fmax", "model"]


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def yaml_value(text, key):
    m = re.search(rf"^{key}:\s*(\S+)", text, re.M)
    return m.group(1) if m else ""


def one(build):
    rep = os.path.join(build, "output", "report")
    row = dict.fromkeys(COLS, "")
    row["build"] = build
    text = open(os.path.join(build, "build.yaml")).read()
    row["target_fps"], row["part"] = yaml_value(text, "target_fps"), yaml_value(text, "fpga_part")
    mp = os.path.join(build, "model_path.txt")
    row["model"] = open(mp).read().strip() if os.path.exists(mp) else ""
    rt = os.path.join(build, "result.txt")
    if os.path.exists(rt):
        parts = open(rt).read().split()
        row["rc"] = parts[0] if parts else ""
        row["build_h"] = f"{int(parts[1]) / 3600:.2f}" if len(parts) > 1 else ""
    ooc = load(os.path.join(rep, "ooc_synth_and_timing.json"))
    if ooc:
        row.update(LUT=ooc.get("LUT", ""), FF=ooc.get("FF", ""), URAM=ooc.get("URAM", ""), DSP=ooc.get("DSP", ""),
                   BRAM18=2 * ooc.get("BRAM_36K", 0) + ooc.get("BRAM_18K", 0),
                   fmax_mhz=f"{ooc['fmax_mhz']:.1f}" if "fmax_mhz" in ooc else "",
                   power_w=ooc.get("total_power_W", ""))
    sim = load(os.path.join(rep, "rtlsim_performance.json"))
    if isinstance(sim, list) and sim and isinstance(sim[0], dict):
        sim = sim[0]
    if isinstance(sim, dict):
        iv = sim.get("intervals") or [sim.get("stable_throughput[cycles]") or sim.get("interval")]
        lat = sim.get("latency_cycles") or [sim.get("latency_cycles")]
        iv, lat = (iv[-1] if iv else None), (lat[0] if lat else None)
        if iv:
            row["interval_cyc"] = iv
            row["fps_at_200"] = round(200e6 / iv)
            if row["fmax_mhz"]:
                row["fps_at_fmax"] = round(float(row["fmax_mhz"]) * 1e6 / iv)
        if lat:
            row["latency_cyc"] = lat
            if row["fmax_mhz"]:
                row["latency_us_at_fmax"] = f"{lat / float(row['fmax_mhz']):.2f}"
    return row


def builds(root):
    for d, sub, files in os.walk(root):
        sub[:] = [s for s in sub if s not in PRUNE]
        if "build.yaml" in files and os.path.isdir(os.path.join(d, "output", "report")):
            yield d


def main(argv):
    grep = argv[argv.index("--grep") + 1] if "--grep" in argv else ""
    skip = {argv.index("--grep") + 1} if grep else set()
    roots = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in skip]
    roots = roots or ["/mnt/data6/finn_plus_work"]
    rows = [one(b) for r in roots for b in sorted(builds(r)) if grep in b]
    if "--csv" in argv:
        w = csv.DictWriter(sys.stdout, COLS)
        w.writeheader()
        w.writerows(rows)
        return
    show = [c for c in COLS if c not in ("part", "model")]
    print("| " + " | ".join(show) + " |")
    print("|" + "---|" * len(show))
    for r in rows:
        r = dict(r, build=r["build"].replace("/mnt/data6/finn_plus_work/", ""))
        print("| " + " | ".join(str(r[c]) for c in show) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
