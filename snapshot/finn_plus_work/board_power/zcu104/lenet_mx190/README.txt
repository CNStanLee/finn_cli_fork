ZCU104 board-power measurement package: lenet_mx190
======================================================================
Design under test : LeNet-5 mixed, 190k FPS target (both HGQ convolutions unrolled as adder graphs, three lane-aligned 1:4 dense layers folded in the sparse MVU); OOC-implemented FlowSparse stitched IP (lenet_mx/full/mx1_190000), AXI-stream 8-bit UINT3 pixel in / 16-bit INT16 class accumulator out, one frame = 784 input beats and 10 output beats
Pair              : lenet_mx190 / lenet_mx190_null   (design / its null build: the harness alone)
Board             : Xilinx ZCU104 (xczu7ev-ffvc1156-2-e), JTAG + PS UART0 over USB, no SD card, no Linux
DUT clock         : 200 MHz (MMCM from the PS pl_clk0, gated by a global buffer)
Tools             : Vivado / Vitis / xsct 2022.2
Program           : pwr_app.elf, fw=1.1: the measurement program of the jsc_ours package that ran on the board
                    (fw=1.0), plus one change: a PMIC page that does not exist is no longer counted in I2C_ERRORS and
                    its readings are printed as NA. Output format and load sequence are unchanged. The same file is
                    in every package of this batch (it reads the design's parameters from the PL).
Status            : simulated and timing-clean on the build machine; THIS package has not been run on a board.

The PL holds the design (AXI-stream input and output) between a stimulus ROM (6272 real test vectors,
cycled, offered whenever the design is ready) and a checker that compares every output beat with the expected
ROM (80 beats, cyclic).

The PS program measures the board power in three phases,
  IDLE  the design's clock is gated off
  CLK   the clock runs, no input is offered (tvalid low)
  ACT   the design processes the test vectors at its own rate
5 s each (after 0.3 s of settling), three rounds, about 20 samples per second, and prints everything on the
serial console. The number to take from the log is DELTA_ACTIVE_MINUS_IDLE_mW.


1. Files
----------------------------------------------------------------------
  pwr_lenet_mx190.bit PL image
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
 d) Optional check of the log:   python3 check_log.py lenet_mx190.log --frames-per-mcycle=9756
 e) To repeat the measurement without reloading, send the character r on the console after DONE.

Leave the board alone during the run (no other JTAG or I2C activity) and let it warm up for a few minutes after
power-on: the 12 V reading is the whole board, including the fan.


3. Output format   (identical to jsc_ours)
----------------------------------------------------------------------
Lines are comma separated; the first field is the record type. Line ends are CR LF.

  BOARD_POWER_HARNESS,fw=1.1,built=..,board=ZCU104
  SEQUENCE,rounds=3,phases=IDLE>CLK>ACT,phase_ms=5000,settle_ms=300,sample_ms=50
  PL,magic=PWR1,design=LMA1,in_w=8,out_w=16,latency=2726,fclk_khz=200000,n_in=6272,n_out=80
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
                              (frames = mismatches = about 3.9e+04 for the 20 ms this takes)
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
  FCLK_NOMINAL_kHz=200000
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
  cycles_round    DUT clock x active time. The active time is 5.30 to 5.33 s, so at 200 MHz:
                  1.055e+09 .. 1.071e+09 per round (nominal 1060000000 for exactly 5.300 s)
  CYCLES          the sum of the three rounds: 3.164e+09 .. 3.214e+09
  f_meas_kHz      200000 within 0.5 % in every C line (the PS timer and pl_clk0 come from the same PS PLL, so
                  this checks the MMCM setting and that the clock ran for the whole phase, not the crystal)
  frames          FRAMES_PER_MCYCLE must be 9756 (+-5): the number of checked output beats per million clock
                  cycles of active time, as in the RTL simulation of this package
  dut_status      0x00 (bit 0 is a sticky trap flag for the processor designs)
The exact counts differ from run to run by the few microseconds of software timing; only the ratios are fixed.


5. Pass criteria
----------------------------------------------------------------------
All of these (the program's own RESULT line and check_log.py test the same list):
  1. PL line present with design=LMA1 and fclk_khz=200000; MMCM_LOCKED=1
  2. SELFTEST_INJECT ... PASS and SELFTEST_RESET ... PASS
  3. INA226 line present; at least 90 good 12 V samples in each of the 9 phases; sample period about 50 ms
  4. three C lines, each with 0 mismatches, frames_round > 0 and f_meas_kHz within 0.5 % of 200000
  5. FRAMES > 0 and equal to frames_total of the last C line; MISMATCHES=0; FRAMES_PER_MCYCLE=9756 (+-5)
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
ACT minus IDLE on the 12 V input is everything that changes when the design's clock domain goes from stopped to
processing: the design itself (clock tree and logic) AND the harness in the same clock domain (stimulus ROM in
LUTs, checker, counters; about 126 LUTs next to the design's 11118), seen through the board's regulators.
The MMCM, the PS and the rest of the board are in all three phases and cancel. The harness share is measured
with the null build lenet_mx190_null (same harness, same clock, no design):

    table value = DELTA_ACTIVE_MINUS_IDLE_mW(lenet_mx190)  -  DELTA_ACTIVE_MINUS_IDLE_mW(lenet_mx190_null)

The per-rail lines are too coarse for this (0.25 W steps in READ_POUT on the board that ran jsc_ours).
Vivado's vectorless estimate for this build attributes 0.191 W to the design and 0.005 W to the
harness; that is an estimate, not a measurement.

7. What the on-board check compares
----------------------------------------------------------------------
Stimulus: the first 8 MNIST test images, cycled, as the integers of the network's first quantiser (3-bit pixels; lenet_mx/export_finn.py, board_input.npy), one pixel per 8-bit beat in row-major order, 784 beats per image. Expected: the 10 class accumulators of each image (INT16, one per 16-bit beat, class 0 first) from the exact integer network of the mixed LeNet-5 checkpoint hgq/runs/MX1/ep828-acc0.9853-ebops1146075.keras (equal to the Keras model on all 10000 test images; the exported FINN model equals it on 200 images; the build's stitched-IP RTL simulation equals it on its verification image). The class score is accumulator x 2 + bias (out_frac -1), the bias added outside the IP.
The bitstream contains FINN's own out-of-context implementation of the IP (netlist of finn_design_routed.dcp), the design of the OOC resource and timing figures; the harness simulations run on that netlist.
Throughput: one image every 1025 cycles in the RTL simulation of the build, i.e. 9756 output beats (10 per image) per million cycles in a long ACT phase.


8. This build
----------------------------------------------------------------------
  DUT clock 200 MHz; post-route timing met: WNS 1.434 ns, WHS 0.010 ns, worst pulse-width slack 1.958 ns
  whole PL: 11244 LUT, 9403 FF, 26 block RAM tiles, 0 DSP
  design alone: 11118 LUT, 9011 FF, 24.5 block RAM tiles, 0 DSP
  PS: ZCU104 board preset of Vivado 2022.2 (xilinx.com:zcu104:part0:1.1), UART0 on MIO 18..19, I2C1 on MIO 16..17,
      pl_clk0 100 MHz, 95 EMIO GPIO (bits 0..31 control, 32..63 read-back), no PS-PL AXI port; psu_init.tcl is
      identical to the one of jsc_ours
  evidence/
             sim_real.log
                 RTL simulation of the harness with the real design, three rounds, delivered vectors: 580 frames, 0 mismatches, PASS
             sim_neg.log
                 negative test: one bit of one expected beat flipped; the mismatch counter counts exactly the frames that used it: 580 frames, 7 mismatches, PASS
             sim_stream.log
                 harness with a toy ready/valid design and random back-pressure: 1486 frames, 0 mismatches, PASS
             sim_restart.log
                 harness with a toy self-running design that restarts its output sequence: 998 frames, 0 mismatches, PASS
             sim_restart_neg.log
                 the same without the restart hook: the checker must report mismatches: 998 frames, 666 mismatches, PASS
             sim_clkgen.log
                 MMCM + clock gate primitive models: frequency, glitch-free asynchronous gating: PASS
             sim_summary.txt
                 all results and the checksums of the simulated sources
             run_tcl_dryrun.log
                 run.tcl executed against stubs (no hardware)
             hosttest_example_output_MODEL_NOT_A_MEASUREMENT.log
                 the program on the build machine against a software model of the board
             timing_summary.rpt, utilization*.rpt, power_estimate*.rpt, ... post-route reports of this bitstream;
             build_result.txt (clock, slack, utilisation, checksums)
