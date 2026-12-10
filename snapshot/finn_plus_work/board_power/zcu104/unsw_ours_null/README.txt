ZCU104 board-power measurement package: unsw_ours_null
======================================================================
Design under test : NULL build of unsw_ours: harness alone (593-bit stimulus, 11-bit checker, one beat per cycle), no design
Pair              : unsw_ours / unsw_ours_null   (design / its null build: the harness alone)
Board             : Xilinx ZCU104 (xczu7ev-ffvc1156-2-e), JTAG + PS UART0 over USB, no SD card, no Linux
DUT clock         : 500 MHz (MMCM from the PS pl_clk0, gated by a global buffer)
Tools             : Vivado / Vitis / xsct 2022.2
Program           : pwr_app.elf, fw=1.1: the measurement program of the jsc_ours package that ran on the board
                    (fw=1.0), plus one change: a PMIC page that does not exist is no longer counted in I2C_ERRORS and
                    its readings are printed as NA. Output format and load sequence are unchanged. The same file is
                    in every package of this batch (it reads the design's parameters from the PL).
Status            : simulated and timing-clean on the build machine; THIS package has not been run on a board.

THIS IS THE NULL BUILD OF THE PACKAGE unsw_ours: the same harness (stimulus ROM, checker, counters, clock
generator) at the same clock, with the stimulus running at the same rate, but WITHOUT the design. The checker
is fed with the expected data itself, so that it toggles as it does behind the real design. It measures what
the harness alone contributes. Run it right before unsw_ours, with the same procedure:

    table value = DELTA_ACTIVE_MINUS_IDLE_mW(unsw_ours)  -  DELTA_ACTIVE_MINUS_IDLE_mW(unsw_ours_null)

The PS program measures the board power in three phases,
  IDLE  the design's clock is gated off
  CLK   the clock runs, the stimulus is stopped
  ACT   the stimulus runs at one vector per clock cycle (into nothing)
5 s each (after 0.3 s of settling), three rounds, about 20 samples per second, and prints everything on the
serial console. The number to take from the log is DELTA_ACTIVE_MINUS_IDLE_mW.


1. Files
----------------------------------------------------------------------
  pwr_unsw_ours_null.bit PL image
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
 d) Optional check of the log:   python3 check_log.py unsw_ours_null.log --frames-per-mcycle=1000000
 e) To repeat the measurement without reloading, send the character r on the console after DONE.

Leave the board alone during the run (no other JTAG or I2C activity) and let it warm up for a few minutes after
power-on: the 12 V reading is the whole board, including the fan.


3. Output format   (identical to jsc_ours)
----------------------------------------------------------------------
Lines are comma separated; the first field is the record type. Line ends are CR LF.

  BOARD_POWER_HARNESS,fw=1.1,built=..,board=ZCU104
  SEQUENCE,rounds=3,phases=IDLE>CLK>ACT,phase_ms=5000,settle_ms=300,sample_ms=50
  PL,magic=PWR1,design=UNSN,in_w=593,out_w=11,latency=9,fclk_khz=500000,n_in=256,n_out=256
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
                              (frames = mismatches = about 1e+07 for the 20 ms this takes)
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
  FCLK_NOMINAL_kHz=500000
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
  cycles_round    DUT clock x active time. The active time is 5.30 to 5.33 s, so at 500 MHz:
                  2.637e+09 .. 2.678e+09 per round (nominal 2650000000 for exactly 5.300 s)
  CYCLES          the sum of the three rounds: 7.910e+09 .. 8.035e+09
  f_meas_kHz      500000 within 0.5 % in every C line (the PS timer and pl_clk0 come from the same PS PLL, so
                  this checks the MMCM setting and that the clock ran for the whole phase, not the crystal)
  frames          FRAMES_PER_MCYCLE must be 1000000 (+-1): one frame per clock cycle, so frames_round =
                  cycles_round, except in round 1 where the two stages of the stimulus pipeline fill first
                  (frames_round = cycles_round - 2)
  dut_status      0x00 (bit 0 is a sticky trap flag for the processor designs)
The exact counts differ from run to run by the few microseconds of software timing; only the ratios are fixed.


5. Pass criteria
----------------------------------------------------------------------
All of these (the program's own RESULT line and check_log.py test the same list):
  1. PL line present with design=UNSN and fclk_khz=500000; MMCM_LOCKED=1
  2. SELFTEST_INJECT ... PASS and SELFTEST_RESET ... PASS
  3. INA226 line present; at least 90 good 12 V samples in each of the 9 phases; sample period about 50 ms
  4. three C lines, each with 0 mismatches, frames_round > 0 and f_meas_kHz within 0.5 % of 500000
  5. FRAMES > 0 and equal to frames_total of the last C line; MISMATCHES=0; FRAMES_PER_MCYCLE=1000000 (+-500)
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
ACT minus IDLE of this null build is the harness of unsw_ours alone: its clock tree, the stimulus ROM and
registers running at the rate of the real build, and the checker toggling on the expected data. There is no
design and nothing is connected to the stimulus outputs. Subtract it from the value of unsw_ours.
MISMATCHES=0 says nothing about a design here: the checker compares the expected data with itself (the
self-test with error injection still has to pass).
Vivado's vectorless estimate for this build attributes 0.086 W to the harness (an estimate).

7. This build
----------------------------------------------------------------------
  DUT clock 500 MHz; post-route timing met: WNS 0.464 ns, WHS 0.006 ns, worst pulse-width slack 0.710 ns
  whole PL: 1999 LUT, 1546 FF, 0 block RAM tiles, 0 DSP
  stub in place of the design: 99 LUT, 9 FF, 0 block RAM tiles, 0 DSP
  PS: ZCU104 board preset of Vivado 2022.2 (xilinx.com:zcu104:part0:1.1), UART0 on MIO 18..19, I2C1 on MIO 16..17,
      pl_clk0 100 MHz, 95 EMIO GPIO (bits 0..31 control, 32..63 read-back), no PS-PL AXI port; psu_init.tcl is
      identical to the one of jsc_ours
  evidence/
             sim_real.log
                 RTL simulation of the harness with the null stub, three rounds, delivered vectors: 3000 frames, 0 mismatches, PASS
             sim_clkgen.log
                 MMCM + clock gate primitive models: frequency, glitch-free asynchronous gating: PASS
             sim_postroute.log
                 functional simulation of the complete placed-and-routed PL netlist of this bitstream, driven through the PS GPIO: 3001 frames, 0 mismatches, PASS
             sim_summary.txt
                 all results and the checksums of the simulated sources
             run_tcl_dryrun.log
                 run.tcl executed against stubs (no hardware)
             hosttest_example_output_MODEL_NOT_A_MEASUREMENT.log
                 the program on the build machine against a software model of the board
             timing_summary.rpt, utilization*.rpt, power_estimate*.rpt, ... post-route reports of this bitstream;
             build_result.txt (clock, slack, utilisation, checksums)
