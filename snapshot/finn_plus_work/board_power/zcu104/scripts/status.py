#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Rewrite STATUS.md from what is on disk (build/<design>/out/result.txt, stamps, packages). Called at the end of
every chain (scripts/all.sh); the hand-written notes live in STATUS_NOTES.md and are appended."""
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["jsc_ours", "jsc_ours_null", "unsw_ours", "unsw_ours_null", "jsc_finn", "jsc_finn_null", "unsw_finn",
         "unsw_finn_null", "rv_dense", "rv_dense_null", "rv_ours", "rv_ours_null"]
STEPS = ["presim", "build", "netlist", "sim", "sw", "hosttest", "package", "dryrun"]


def kv(path):
    try:
        return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    except OSError:
        return {}


rows = []
names = ORDER + sorted(p.name for p in (ROOT / "designs").iterdir() if p.is_dir() and p.name not in ORDER)
for n in names:
    r = kv(ROOT / "build" / n / "out" / "result.txt")
    st = ROOT / "build" / n / "stamps"
    done = [s for s in STEPS if (st / s).exists()]
    pkg = (ROOT / n / "SHA256SUMS").exists()
    if n == "jsc_ours":
        state = "DELIVERED (ran on the board, PASS); do not rebuild"
    elif all(x in done for x in STEPS[1:]) and pkg:
        state = "PACKAGED, ready for the board host"
    elif done:
        state = "in progress: done " + ", ".join(done) + "; next " + next(s for s in STEPS if s not in done)
    elif (ROOT / "designs" / n / "design.cfg").exists():
        state = "prepared (design.cfg), chain not run"
    else:
        state = "not started"
    met = {"1": "met", "0": "NOT met"}.get(r.get("timing_met", ""), "")
    rows.append(f"| {n} | {state} | {int(r['fclk_khz']) / 1000:g} MHz | {r.get('wns_ns', '')} ns ({met}) | "
                f"{r.get('total_lut', '')} / {r.get('total_ff', '')} / {r.get('total_bram_tiles', '')} / {r.get('total_dsp', '')} | "
                f"{r.get('dut_lut', '')} / {r.get('dut_ff', '')} / {r.get('dut_bram_tiles', '')} / {r.get('dut_dsp', '')} |"
                if r else f"| {n} | {state} | | | | |")
notes = ROOT / "STATUS_NOTES.md"
(ROOT / "STATUS.md").write_text(
    "# ZCU104 board-power packages: status\n\n"
    f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} by scripts/status.py from the state on disk "
    "(build/<design>/out/result.txt, build/<design>/stamps, <design>/SHA256SUMS).\n"
    "Continue an interrupted chain with `scripts/start.sh <design>` (finished steps are skipped), wait with "
    "`scripts/wait.sh <design>`; one chain at a time.\n\n"
    "| package | state | DUT clock | WNS | whole PL: LUT / FF / BRAM tiles / DSP | DUT: LUT / FF / BRAM tiles / DSP |\n"
    "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
    + (notes.read_text() if notes.exists() else ""))
print((ROOT / "STATUS.md").read_text())
