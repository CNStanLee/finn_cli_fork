#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""package.py <design> : assemble the hand-over package <design>/ from build/<design>/out and the evidence.

  <design>/  pwr_<design>.bit  psu_init.tcl  pwr_app.elf  run.tcl  check_log.py  README.txt  SHA256SUMS  evidence/
Refuses to package a build whose timing is not met or whose files do not belong together."""
import datetime
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def kv(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("'")
    return out


def die(msg):
    sys.exit(f"package.py: {msg}")


def main():
    d = sys.argv[1]
    b, p = ROOT / "build" / d, ROOT / d
    o, r, ev = b / "out", b / "reports", p / "evidence"
    res, cfg, c = kv(o / "result.txt"), kv(b / "cfg.sh"), kv(ROOT / "designs" / d / "design.cfg")
    if res.get("timing_met") != "1":
        die("timing not met: not packaging")
    bit, xsa, psu, elf = o / f"pwr_{d}.bit", o / f"pwr_{d}.xsa", o / "psu_init.tcl", o / "pwr_app.elf"
    for f in (bit, xsa, psu, elf):
        if not f.is_file() or f.stat().st_size == 0:
            die(f"missing {f}")
    with zipfile.ZipFile(xsa) as z:     # the bitstream and psu_init.tcl must be those of the XSA
        if z.read(f"pwr_{d}.bit") != bit.read_bytes():
            die("bitstream differs from the one in the XSA")
        if z.read("psu_init.tcl") != psu.read_bytes():
            die("psu_init.tcl differs from the one in the XSA")
    if elf.stat().st_mtime < xsa.stat().st_mtime:
        die("pwr_app.elf is older than the XSA: run the sw step again")
    null = cfg["CFG_NULL"] == "1"
    mode = int(cfg["CFG_MODE"])
    need = ["real"] + ([] if null else ["neg"])
    for s in need:
        f = ev / f"sim_{s}.log"
        if not f.is_file() or "tb_errors=0 PASS" not in f.read_text():
            die(f"simulation evidence {f.name} missing or not PASS")
    post = ev / "sim_postroute.log"
    nl = b / "netlist" / "pwr_board_top_funcsim.v"
    if c.get("POSTROUTE", "1") == "0":
        post.unlink(missing_ok=True)
    elif not post.is_file() or "tb_errors=0 PASS" not in post.read_text() or nl.stat().st_mtime < bit.stat().st_mtime:
        die("post-route simulation missing, not PASS, or older than the bitstream")

    fpm_cfg = c.get("FRAMES_PER_MCYCLE", "")
    if fpm_cfg:       # the expectation written into the README must be what the simulation shows
        mm = re.search(r"^RESULT .*frames=(\d+) cycles=(\d+)", (ev / "sim_real.log").read_text(), re.M)
        got = int(mm.group(1)) * 1e6 / int(mm.group(2))
        if abs(got - int(fpm_cfg)) > 0.03 * int(fpm_cfg):
            die(f"FRAMES_PER_MCYCLE={fpm_cfg} in design.cfg, but the simulation shows {got:.0f}")
    fk = int(res["fclk_khz"])
    fm = f"{fk / 1000:g}"
    ident, desc = c["ID"], c["DESCRIPTION"]
    fpm = c.get("FRAMES_PER_MCYCLE", "")
    n_in, n_out, in_w, out_w, lat = (cfg[k] for k in ("CFG_N_IN", "CFG_N_OUT", "CFG_IN_W", "CFG_OUT_W", "CFG_LATENCY"))
    null_of = c.get("NULL_OF", "")
    pair = f"{null_of} / {d}" if null else f"{d} / {d}_null"

    shutil.copy2(bit, p / bit.name)
    shutil.copy2(psu, p / "psu_init.tcl")
    shutil.copy2(elf, p / "pwr_app.elf")
    shutil.copy2(ROOT / "pkg_template" / "run.tcl", p / "run.tcl")
    shutil.copy2(ROOT / "pkg_template" / "check_log.py", p / "check_log.py")
    for name in ("timing_summary.rpt", "timing_worst_setup.rpt", "timing_exceptions.rpt", "check_timing.rpt", "cdc.rpt",
                 "clocks.rpt", "utilization.rpt", "utilization_hier.rpt", "utilization_dut.rpt", "power_estimate.rpt",
                 "power_estimate_hier.rpt", "ps_config.txt"):
        shutil.copy2(r / name, ev / name)
    fw_ver = re.search(r'#define FW_VERSION\s+"([^"]+)"', (ROOT / "sw/src/main.c").read_text()).group(1)
    fw_from = (ROOT / "build/_fw/built_from").read_text().strip() if (ROOT / "build/_fw/built_from").exists() else d
    (ev / "build_result.txt").write_text(
        (o / "result.txt").read_text()
        + f"xsa_sha256={hashlib.sha256(xsa.read_bytes()).hexdigest()}\n"
        + f"program_sha256={hashlib.sha256(elf.read_bytes()).hexdigest()}\nprogram_version={fw_ver}\n"
        + f"program_built_from={fw_from}\npackaged={datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")

    def pw(inst):
        m = re.search(rf"^\|\s+{inst}\s+\|\s+([\d.]+)", (r / "power_estimate_hier.rpt").read_text(), re.M)
        return m.group(1) if m else "?"

    # ---------------------------------------------------------------- text blocks that depend on the kind of design
    if mode == 0:
        what = (f"The PL holds the design between a stimulus ROM ({n_in} real test vectors, cycled) and a checker that compares\n"
                "every output with the expected ROM.")
        ph_clk, ph_act = "the clock runs, the design's inputs are static", "the design processes one test vector per clock cycle"
    elif mode == 1:
        what = (f"The PL holds the design (AXI-stream input and output) between a stimulus ROM ({n_in} real test vectors,\n"
                f"cycled, offered whenever the design is ready) and a checker that compares every output beat with the expected\n"
                f"ROM ({n_out} beats, cyclic).")
        ph_clk, ph_act = "the clock runs, no input is offered (tvalid low)", "the design processes the test vectors at its own rate"
    else:
        what = (f"The PL holds the processor system with its firmware in block RAM. While enabled, the firmware runs the network\n"
                f"on the test vectors stored in its memory, in a loop, and writes every result word to its output port; a checker\n"
                f"compares every word with the expected ROM ({n_out} words, cyclic).")
        ph_clk, ph_act = "the clock runs, the processor is held in reset", "the processor runs the network, restarted from reset at the start of the phase"
    if null:
        what = (f"THIS IS THE NULL BUILD OF THE PACKAGE {null_of}: the same harness (stimulus ROM, checker, counters, clock\n"
                f"generator) at the same clock, with the stimulus running at the same rate, but WITHOUT the design. The checker\n"
                f"is fed with the expected data itself, so that it toggles as it does behind the real design. It measures what\n"
                f"the harness alone contributes. Run it right before {null_of}, with the same procedure:\n\n"
                f"    table value = DELTA_ACTIVE_MINUS_IDLE_mW({null_of})  -  DELTA_ACTIVE_MINUS_IDLE_mW({d})")
        ph_act = {0: "the stimulus runs at one vector per clock cycle (into nothing)",
                  1: "the stimulus runs at the rate at which the design accepts it (into nothing)",
                  2: "the checker receives one expected word at the average rate of the processor's reports"}[mode]
        ph_clk = "the clock runs, the stimulus is stopped"
    if fpm:
        tol = max(1, round(int(fpm) * 0.0005))
        chkopt = f" --frames-per-mcycle={fpm}"
        fpm_crit = f"; FRAMES_PER_MCYCLE={fpm} (+-{tol})"
        if fpm == "1000000":
            fpm_expect = (f"FRAMES_PER_MCYCLE must be {fpm} (+-1): one frame per clock cycle, so frames_round =\n"
                          "                  cycles_round, except in round 1 where the two stages of the stimulus pipeline fill first\n"
                          "                  (frames_round = cycles_round - 2)")
        else:
            fpm_expect = (f"FRAMES_PER_MCYCLE must be {fpm} (+-{tol}): the number of checked output beats per million clock\n"
                          "                  cycles of active time, as in the RTL simulation of this package")
    else:
        chkopt, fpm_crit = "", ""
        fpm_expect = "FRAMES_PER_MCYCLE is the throughput in frames per million clock cycles (no expectation set)"
    selftest_frames = f"{fk * 20 * (int(fpm) if fpm else 1000000) / 1e6:.2g}"
    lo, hi = fk * 5300 * 0.995, fk * 5330 * 1.005
    tl, dl = int(res["total_lut"]), int(res["dut_lut"])
    if null:
        contains = (f"ACT minus IDLE of this null build is the harness of {null_of} alone: its clock tree, the stimulus ROM and\n"
                    f"registers running at the rate of the real build, and the checker toggling on the expected data. There is no\n"
                    f"design and nothing is connected to the stimulus outputs. Subtract it from the value of {null_of}.\n"
                    f"MISMATCHES=0 says nothing about a design here: the checker compares the expected data with itself (the\n"
                    f"self-test with error injection still has to pass).\n"
                    f"Vivado's vectorless estimate for this build attributes {pw('u_harness')} W to the harness (an estimate).")
    else:
        contains = (f"ACT minus IDLE on the 12 V input is everything that changes when the design's clock domain goes from stopped to\n"
                    f"processing: the design itself (clock tree and logic) AND the harness in the same clock domain (stimulus ROM in\n"
                    f"LUTs, checker, counters; about {tl - dl} LUTs next to the design's {dl}), seen through the board's regulators.\n"
                    f"The MMCM, the PS and the rest of the board are in all three phases and cancel. The harness share is measured\n"
                    f"with the null build {d}_null (same harness, same clock, no design):\n\n"
                    f"    table value = DELTA_ACTIVE_MINUS_IDLE_mW({d})  -  DELTA_ACTIVE_MINUS_IDLE_mW({d}_null)\n\n"
                    f"The per-rail lines are too coarse for this (0.25 W steps in READ_POUT on the board that ran jsc_ours).\n"
                    f"Vivado's vectorless estimate for this build attributes {pw('u_dut')} W to the design and {pw('u_harness')} W to the\n"
                    f"harness; that is an estimate, not a measurement.")
    check_note = c.get("CHECK_NOTE", "")
    checked = ""
    if check_note:
        checked = "\n\n7. What the on-board check compares\n" + "-" * 70 + "\n" + "\n".join(
            line.strip() for line in check_note.split("\\n")) + "\n"
    sims = []
    for name, text in (
            ("sim_real.log", "RTL simulation of the harness with " + ("the null stub" if null else "the real design") + ", three rounds, delivered vectors"),
            ("sim_real2000.log", "the same with 2000 vectors"),
            ("sim_neg.log", "negative test: one bit of one expected beat flipped; the mismatch counter counts exactly the frames that used it"),
            ("sim_stream.log", "harness with a toy ready/valid design and random back-pressure"),
            ("sim_restart.log", "harness with a toy self-running design that restarts its output sequence"),
            ("sim_restart_neg.log", "the same without the restart hook: the checker must report mismatches"),
            ("sim_clkgen.log", "MMCM + clock gate primitive models: frequency, glitch-free asynchronous gating"),
            ("sim_postroute.log", "functional simulation of the complete placed-and-routed PL netlist of this bitstream, driven through the PS GPIO"),
            ("sim_summary.txt", "all results and the checksums of the simulated sources"),
            ("run_tcl_dryrun.log", "run.tcl executed against stubs (no hardware)"),
            ("hosttest_example_output_MODEL_NOT_A_MEASUREMENT.log", "the program on the build machine against a software model of the board")):
        f = ev / name
        if f.is_file() or name == "run_tcl_dryrun.log":
            result = ""
            if f.is_file() and name.startswith("sim_") and name.endswith(".log"):
                m = re.search(r"^RESULT .*", f.read_text(), re.M)
                if m:
                    mm = re.search(r"frames=(\d+).*?mismatches=(\d+)", m.group(0))
                    result = (f": {mm.group(1)} frames, {mm.group(2)} mismatches, " if mm else ": ") + ("PASS" if m.group(0).endswith("PASS") else "FAIL")
            sims.append(f"             {name}\n                 {text}{result}")
    sims_text = "\n".join(sims)

    readme = f"""ZCU104 board-power measurement package: {d}
======================================================================
Design under test : {desc}
Pair              : {pair}   (design / its null build: the harness alone)
Board             : Xilinx ZCU104 (xczu7ev-ffvc1156-2-e), JTAG + PS UART0 over USB, no SD card, no Linux
DUT clock         : {fm} MHz (MMCM from the PS pl_clk0, gated by a global buffer)
Tools             : Vivado / Vitis / xsct 2022.2
Program           : pwr_app.elf, fw={fw_ver}: the measurement program of the jsc_ours package that ran on the board
                    (fw=1.0), plus one change: a PMIC page that does not exist is no longer counted in I2C_ERRORS and
                    its readings are printed as NA. Output format and load sequence are unchanged. The same file is
                    in every package of this batch (it reads the design's parameters from the PL).
Status            : simulated and timing-clean on the build machine; THIS package has not been run on a board.

{what}

The PS program measures the board power in three phases,
  IDLE  the design's clock is gated off
  CLK   {ph_clk}
  ACT   {ph_act}
5 s each (after 0.3 s of settling), three rounds, about 20 samples per second, and prints everything on the
serial console. The number to take from the log is DELTA_ACTIVE_MINUS_IDLE_mW.


1. Files
----------------------------------------------------------------------
  {bit.name:<19} PL image
  psu_init.tcl        PS initialisation (from the same Vivado build as the PL image)
  pwr_app.elf         bare-metal program for Cortex-A53 #0
  run.tcl             xsct script: loads the three files above and starts the program
  check_log.py        optional: checks a captured serial log against the pass criteria (python3, no packages)
  SHA256SUMS          checksums of every file of the package
  evidence/           simulation logs, timing and utilisation reports of this build (not needed on the board)

Check the copy first:      sha256sum -c SHA256SUMS


2. How to run   (the same procedure as for jsc_ours)
----------------------------------------------------------------------
Serial console: PS UART0 of the ZCU104, 115200 baud, 8 data bits, no parity, 1 stop bit, no flow control.

 a) Start capturing the serial console to a file BEFORE loading (the program prints as soon as it starts).
 b) Load and start (xsct of Vitis 2022.2 on the PATH; hw_server must be able to reach the board; nothing else
    may hold the JTAG cable), from this directory:
        xsct run.tcl
    run.tcl does: connect, source psu_init.tcl, rst -system, psu_init, fpga -no-revision-check <bit>,
    psu_post_config, psu_ps_pl_isolation_removal, psu_ps_pl_reset_config, psu_protection, then on A53 #0:
    rst -processor, mwr 0xFFFD0000 0, dow <elf>, con. It prints APP RUNNING when the program has been started.
    Optional environment: HW_SERVER_URL (e.g. tcp:127.0.0.1:3121), ZCU104_CABLE (substring of the JTAG cable name
    when several cables are attached).
 c) The run takes about 55 s from APP RUNNING and ends with the line DONE. Keep the complete log.
 d) Optional check of the log:   python3 check_log.py {d}.log{chkopt}
 e) To repeat the measurement without reloading, send the character r on the console after DONE.

Leave the board alone during the run (no other JTAG or I2C activity) and let it warm up for a few minutes after
power-on: the 12 V reading is the whole board, including the fan.


3. Output format   (identical to jsc_ours)
----------------------------------------------------------------------
Lines are comma separated; the first field is the record type. Line ends are CR LF.

  BOARD_POWER_HARNESS,fw={fw_ver},built=..,board=ZCU104
  SEQUENCE,rounds=3,phases=IDLE>CLK>ACT,phase_ms=5000,settle_ms=300,sample_ms=50
  PL,magic=PWR1,design={ident},in_w={in_w},out_w={out_w},latency={lat},fclk_khz={fk},n_in={n_in},n_out={n_out}
                              read back from the PL image; must be exactly this line
  MMCM_LOCKED=1
  INA226,addr=0x40,mux_ch=3,mfr=0x5449,die=0x226x,config=0x4527,shunt_mOhm=5,bus_mV=<about 12100>
  PMBUS_READ_MODE=repeated-start | stop-start
  PMIC,<rail>,<addr>,<page>,<VOUT_MODE>,<READ_VOUT raw>,<READ_IOUT raw>,<READ_POUT raw>,<VOUT V>,<IOUT A>,<POUT W>,<present>
                              10 lines, rails U175p0..U175p4 (0x43) and U180p0..U180p4 (0x44). A page the PMIC
                              refuses (U175p3) is printed with 0xFF.. raw values, NA, present=0 and
                              ",transfer_error_mask=0x01", and as NA from then on.
  SELFTEST_INJECT,frames=<n>,mismatches=<n>,first_bad_frame=0,PASS
                              one expected bit is inverted on purpose: every frame must be a mismatch
                              (frames = mismatches = about {selftest_frames} for the 20 ms this takes)
  SELFTEST_RESET,frames=0,mismatches=0,PASS
  H,round,phase,t_ms,p12_mW,U175p0_mW,...,U180p4_mW                     column names of the S lines
  S,<round>,<phase>,<t_ms>,<p12_mW>,<10 rail values in mW or NA>         one line per sample, about 100 per phase
  C,<round>,<frames_total>,<mismatches_total>,<frames_round>,<cycles_round>,<active_us>,<f_meas_kHz>,<first_bad_frame or -1>,<dut_status>
                              after every ACT phase: counters frozen and read. frames = outputs checked,
                              cycles = DUT clock cycles with the stimulus enabled, f_meas = cycles_round / active time
  MEAN_HDR,... / MEAN,<phase>,<n>,<p12 mean>,<p12 standard deviation>,<12 V bus mean in mV>,<10 rail means>
  RAIL_VOUT_V,<10 values>
  ROUND,<round>,<idle_mW>,<clk_mW>,<act_mW>,<act-idle>,<act-clk>         per round, to see drift
  DELTA_RAIL_ACTIVE_MINUS_IDLE_mW,<10 values>
  DELTA_RAIL_ACTIVE_MINUS_CLOCKONLY_mW,<10 values>
  SAMPLES_BAD=<n>
  I2C_ERRORS=<n>              expected 0 with this program
  FCLK_NOMINAL_kHz={fk}
  FCLK_MEASURED_kHz=<mean of the three rounds>
  DELTA_CLOCKONLY_MINUS_IDLE_mW=<x.x>
  DELTA_ACTIVE_MINUS_IDLE_mW=<x.x>            <- the number to take
  DELTA_ACTIVE_MINUS_CLOCKONLY_mW=<x.x>
  CYCLES=<DUT clock cycles of the three ACT phases>
  FRAMES_PER_MCYCLE=<frames per million of those cycles>
  FRAMES=<frames_total after round 3>
  MISMATCHES=<mismatches_total after round 3>
  RESULT=PASS | FAIL,<reasons>
  DONE


4. Expected counter values
----------------------------------------------------------------------
  MISMATCHES      must be 0, and every C line must show 0 mismatches and first_bad_frame -1
  cycles_round    DUT clock x active time. The active time is 5.30 to 5.33 s, so at {fm} MHz:
                  {lo:.3e} .. {hi:.3e} per round (nominal {fk * 5300} for exactly 5.300 s)
  CYCLES          the sum of the three rounds: {3 * lo:.3e} .. {3 * hi:.3e}
  f_meas_kHz      {fk} within 0.5 % in every C line (the PS timer and pl_clk0 come from the same PS PLL, so
                  this checks the MMCM setting and that the clock ran for the whole phase, not the crystal)
  frames          {fpm_expect}
  dut_status      0x00 (bit 0 is a sticky trap flag for the processor designs)
The exact counts differ from run to run by the few microseconds of software timing; only the ratios are fixed.


5. Pass criteria
----------------------------------------------------------------------
All of these (the program's own RESULT line and check_log.py test the same list):
  1. PL line present with design={ident} and fclk_khz={fk}; MMCM_LOCKED=1
  2. SELFTEST_INJECT ... PASS and SELFTEST_RESET ... PASS
  3. INA226 line present; at least 90 good 12 V samples in each of the 9 phases; sample period about 50 ms
  4. three C lines, each with 0 mismatches, frames_round > 0 and f_meas_kHz within 0.5 % of {fk}
  5. FRAMES > 0 and equal to frames_total of the last C line; MISMATCHES=0{fpm_crit}
  6. RESULT=PASS, last line DONE
A run that fails any of them must not be used for the table. Also look at the ROUND lines: the three act-idle
values should agree within the noise (on the board that ran jsc_ours: sample sd about 5 mW, rounds within 1.3 mW).
(The program does not know the design's frame rate: the FRAMES_PER_MCYCLE criterion is checked by check_log.py with
the option shown in section 2, or by eye.)

RESULT=FAIL reasons: PL_IMAGE (GPIO loop-back or magic word wrong: bitstream not loaded, or PS-PL isolation not
removed), MMCM_LOCK, SELFTEST, SNAPSHOT (freeze handshake), CHECKER (mismatches or no frames), FCLK, INA226 (sensor
not found), SAMPLES (too many failed readings). The program still runs the whole sequence and prints DONE.


6. What the number contains
----------------------------------------------------------------------
{contains}{checked}

{"8" if checked else "7"}. This build
----------------------------------------------------------------------
  DUT clock {fm} MHz; post-route timing met: WNS {res['wns_ns']} ns, WHS {res['whs_ns']} ns, worst pulse-width slack {res['wpws_ns']} ns
  whole PL: {res['total_lut']} LUT, {res['total_ff']} FF, {res['total_bram_tiles']} block RAM tiles, {res['total_dsp']} DSP
  {"stub in place of the design" if null else "design alone"}: {res['dut_lut']} LUT, {res['dut_ff']} FF, {res['dut_bram_tiles']} block RAM tiles, {res['dut_dsp']} DSP
  PS: ZCU104 board preset of Vivado 2022.2 (xilinx.com:zcu104:part0:1.1), UART0 on MIO 18..19, I2C1 on MIO 16..17,
      pl_clk0 100 MHz, 95 EMIO GPIO (bits 0..31 control, 32..63 read-back), no PS-PL AXI port; psu_init.tcl is
      {"identical to" if psu.read_bytes() == (ROOT / "jsc_ours/psu_init.tcl").read_bytes() else "NOT identical to"} the one of jsc_ours
  evidence/
{sims_text}
             timing_summary.rpt, utilization*.rpt, power_estimate*.rpt, ... post-route reports of this bitstream;
             build_result.txt (clock, slack, utilisation, checksums)
"""
    (p / "README.txt").write_text(readme)
    files = sorted(str(f.relative_to(p)) for f in p.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (p / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((p / f).read_bytes()).hexdigest()}  {f}\n" for f in files))
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=p, check=True)
    print(f"packaged {p}: {len(files)} files, SHA256SUMS ok")


if __name__ == "__main__":
    main()
