#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Check a captured serial log of the board-power harness and print the numbers for the table.

usage: check_log.py <serial log> [--quiet] [--frames-per-mcycle=N]
       --frames-per-mcycle=N   also require FRAMES_PER_MCYCLE = N within 0.05 % (at least +- 1)
Uses the last complete run in the file (a run starts with BOARD_POWER_HARNESS and ends with DONE).
The means and differences are recomputed from the per-sample lines (integer mW) and compared with what the firmware
printed (computed from the unrounded readings; allowed difference 1.0 mW for a mean, 1.5 mW for a difference).
Exit status 0 = every pass criterion of README.txt holds."""
import math
import statistics
import sys

PHASES = ("IDLE", "CLK", "ACT")


def main():
    quiet = "--quiet" in sys.argv
    fpm = next((int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--frames-per-mcycle=")), None)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    lines = [ln.strip() for ln in open(args[0], errors="replace").read().replace("\r", "").split("\n")]
    lines = [ln for ln in lines if ln]
    starts = [i for i, ln in enumerate(lines) if ln.startswith("BOARD_POWER_HARNESS")]
    ends = [i for i, ln in enumerate(lines) if ln == "DONE"]
    runs = [(s, min(e for e in ends if e > s)) for s in starts if any(e > s for e in ends)]
    if not runs:
        sys.exit("FAIL: no complete run (BOARD_POWER_HARNESS ... DONE) in the log")
    s, e = runs[-1]
    run = lines[s:e + 1]
    fails, notes = [], []

    def need(cond, msg):
        if not cond:
            fails.append(msg)

    def first(prefix):
        return next((ln for ln in run if ln.startswith(prefix)), None)

    def kv(prefix):
        ln = first(prefix + "=")
        return ln.split("=", 1)[1] if ln else None

    # identification
    pl = first("PL,")
    need(pl is not None, "no PL line (harness image not found)")
    plf = dict(f.split("=", 1) for f in pl.split(",")[1:]) if pl else {}
    fclk = int(plf.get("fclk_khz", 0))
    need(kv("MMCM_LOCKED") == "1", "MMCM not locked")
    need(first("INA226,") is not None, "INA226 not identified")
    pmic = [ln.split(",") for ln in run if ln.startswith("PMIC,U")]
    need(len(pmic) == 10, f"{len(pmic)} PMIC identification lines instead of 10")
    st = first("SELFTEST_INJECT")
    need(st is not None and st.endswith(",PASS"), "error-injection self-test did not pass")
    st = first("SELFTEST_RESET")
    need(st is not None and st.endswith(",PASS"), "reset self-test did not pass")

    # samples
    hdr = first("H,")
    cols = hdr.split(",")[4:] if hdr else []
    samp = {}
    t_all = []
    for ln in run:
        if not ln.startswith("S,"):
            continue
        f = ln.split(",")
        need(len(f) == 5 + max(len(cols) - 1, 0), f"sample line with {len(f)} fields: {ln[:60]}")
        if f[4] != "NA":
            samp.setdefault((int(f[1]), f[2]), []).append((int(f[3]), int(f[4])))
        t_all.append(int(f[3]))
    rounds = sorted({r for r, _ in samp})
    need(rounds == [1, 2, 3], f"rounds found: {rounds}")
    for r in rounds:
        for ph in PHASES:
            n = len(samp.get((r, ph), []))
            need(n >= 90, f"round {r} {ph}: only {n} good 12 V samples")
    need(t_all == sorted(t_all), "sample times are not monotonic")
    dts = [b - a for a, b in zip(t_all, t_all[1:]) if b - a < 200]
    if dts:
        need(45 <= statistics.median(dts) <= 55, f"median sample period {statistics.median(dts)} ms (expected 50)")

    def stats(ph, rr=None):
        v = [p for (r, q), lst in samp.items() if q == ph and (rr is None or r == rr) for _, p in lst]
        if not v:
            return float("nan"), float("nan"), 0
        return statistics.fmean(v), (statistics.stdev(v) if len(v) > 1 else 0.0), len(v)

    m = {ph: stats(ph) for ph in PHASES}
    for ph in PHASES:
        ln = first(f"MEAN,{ph},")
        need(ln is not None, f"no MEAN line for {ph}")
        if ln and m[ph][2]:
            need(abs(float(ln.split(",")[3]) - m[ph][0]) <= 1.0, f"MEAN {ph}: firmware {ln.split(',')[3]} vs recomputed {m[ph][0]:.1f}")
    d_ai = m["ACT"][0] - m["IDLE"][0]
    d_ac = m["ACT"][0] - m["CLK"][0]
    for key, val in (("DELTA_ACTIVE_MINUS_IDLE_mW", d_ai), ("DELTA_ACTIVE_MINUS_CLOCKONLY_mW", d_ac)):
        got = kv(key)
        need(got is not None and got != "NA", f"no {key}")
        if got not in (None, "NA"):
            need(abs(float(got) - val) <= 1.5, f"{key}: firmware {got} vs recomputed {val:.1f}")

    # counters
    cl = [ln.split(",") for ln in run if ln.startswith("C,")]
    need(len(cl) == 3, f"{len(cl)} counter lines instead of 3")
    for f in cl:
        need(len(f) == 10, f"counter line with {len(f)} fields")
        need(int(f[3]) == 0, f"round {f[1]}: {f[3]} mismatches (first bad frame {f[8]})")
        need(int(f[4]) > 0, f"round {f[1]}: no frames")
        if fclk and int(f[6]):
            fm = int(f[5]) * 1000 / int(f[6])      # cycles_round / active time
            need(abs(fm - fclk) <= 0.005 * fclk, f"round {f[1]}: measured DUT clock {fm:.0f} kHz, nominal {fclk}")
    if fpm is not None:
        got = kv("FRAMES_PER_MCYCLE")
        need(got not in (None, "NA") and abs(int(got) - fpm) <= max(1, round(fpm * 0.0005)), f"FRAMES_PER_MCYCLE={got}, expected {fpm}")
    frames, mism = kv("FRAMES"), kv("MISMATCHES")
    need(frames is not None and int(frames) > 0, "FRAMES missing or 0")
    need(mism == "0", f"MISMATCHES={mism}")
    if cl and frames:
        need(int(cl[-1][2]) == int(frames), "FRAMES differs from the last counter line")
    res = kv("RESULT")
    need(res == "PASS", f"firmware RESULT={res}")
    need(run[-1] == "DONE", "the run does not end with DONE")

    def se(a, b):
        return math.sqrt(m[a][1] ** 2 / max(m[a][2], 1) + m[b][1] ** 2 / max(m[b][2], 1))

    per_round = []
    for r in rounds:
        a, i, c = stats("ACT", r)[0], stats("IDLE", r)[0], stats("CLK", r)[0]
        per_round.append((a - i, a - c))
    print(f"design {plf.get('design', '?')}  DUT clock {fclk / 1000:.1f} MHz  frames {frames}  mismatches {mism}  "
          f"frames per million cycles {kv('FRAMES_PER_MCYCLE')}")
    for ph in PHASES:
        print(f"  {ph:<4} mean {m[ph][0]:9.1f} mW   sd {m[ph][1]:5.1f} mW   n {m[ph][2]}")
    print(f"ACTIVE_MINUS_IDLE_mW      {d_ai:7.1f}  (standard error {se('ACT', 'IDLE'):.1f}; per round: "
          + ", ".join(f"{x:.1f}" for x, _ in per_round) + ")")
    print(f"ACTIVE_MINUS_CLOCKONLY_mW {d_ac:7.1f}  (standard error {se('ACT', 'CLK'):.1f}; per round: "
          + ", ".join(f"{y:.1f}" for _, y in per_round) + ")")
    if not quiet:
        for name in ("DELTA_RAIL_ACTIVE_MINUS_IDLE_mW", "RAIL_VOUT_V"):
            ln = first(name)
            if ln and cols:
                print(f"{name}: " + ", ".join(f"{c.replace('_mW', '')}={v}" for c, v in zip(cols[1:], ln.split(",")[1:])))
    if fails:
        print("CHECK: FAIL")
        for f in fails:
            print("  - " + f)
        sys.exit(1)
    print("CHECK: PASS")


if __name__ == "__main__":
    main()
