# ZCU104 board-power packages: status

Generated 2026-12-22 01:30 by scripts/status.py from the state on disk (build/<design>/out/result.txt, build/<design>/stamps, <design>/SHA256SUMS).
Continue an interrupted chain with `scripts/start.sh <design>` (finished steps are skipped), wait with `scripts/wait.sh <design>`; one chain at a time.

| package | state | DUT clock | WNS | whole PL: LUT / FF / BRAM tiles / DSP | DUT: LUT / FF / BRAM tiles / DSP |
|---|---|---|---|---|---|
| jsc_ours | DELIVERED (ran on the board, PASS); do not rebuild | 500 MHz | 0.130 ns (met) | 2639 / 2454 / 0 / 0 | 1861 / 1667 / 0 / 0 |
| jsc_ours_null | PACKAGED, ready for the board host | 500 MHz | 0.310 ns (met) | 800 / 816 / 0 / 0 | 22 / 10 / 0 / 0 |
| unsw_ours | PACKAGED, ready for the board host | 500 MHz | 0.412 ns (met) | 2269 / 1912 / 0 / 0 | 369 / 371 / 0 / 0 |
| unsw_ours_null | PACKAGED, ready for the board host | 500 MHz | 0.464 ns (met) | 1999 / 1546 / 0 / 0 | 99 / 9 / 0 / 0 |
| jsc_finn | PACKAGED, ready for the board host | 200 MHz | 0.123 ns (met) | 74231 / 35611 / 0 / 0 | 73359 / 34797 / 0 / 0 |
| jsc_finn_null | PACKAGED, ready for the board host | 200 MHz | 2.686 ns (met) | 901 / 907 / 0 / 0 | 23 / 64 / 0 / 0 |
| unsw_finn | PACKAGED, ready for the board host | 500 MHz | 0.048 ns (met) | 18396 / 15147 / 0 / 0 | 14866 / 12633 / 0 / 0 |
| unsw_finn_null | PACKAGED, ready for the board host | 500 MHz | 0.325 ns (met) | 3784 / 2794 / 0 / 0 | 204 / 36 / 0 / 0 |
| rv_dense | PACKAGED, ready for the board host | 400 MHz | 0.166 ns (met) | 1552 / 1327 / 2 / 4 | 1409 / 927 / 2 / 4 |
| rv_dense_null | PACKAGED, ready for the board host | 400 MHz | 1.147 ns (met) | 153 / 435 / 0 / 0 | 15 / 17 / 0 / 0 |
| rv_ours | PACKAGED, ready for the board host | 400 MHz | 0.188 ns (met) | 1560 / 1279 / 4 / 4 | 1419 / 880 / 4 / 4 |
| rv_ours_null | PACKAGED, ready for the board host | 400 MHz | 0.924 ns (met) | 164 / 430 / 0 / 0 | 20 / 12 / 0 / 0 |
| lenet_common | not started | | | | |
| lenet_dx10 | PACKAGED, ready for the board host | 200 MHz | 1.012 ns (met) | 3906 / 5326 / 45 / 31 | 3779 / 4930 / 43 / 31 |
| lenet_dx10_null | PACKAGED, ready for the board host | 200 MHz | 2.985 ns (met) | 200 / 456 / 1.5 / 0 | 39 / 37 / 0 / 0 |
| lenet_dx190 | PACKAGED, ready for the board host | 200 MHz | 1.261 ns (met) | 14264 / 20456 / 43 / 111 | 14137 / 20060 / 41 / 111 |
| lenet_dx190_null | PACKAGED, ready for the board host | 200 MHz | 3.196 ns (met) | 190 / 446 / 1.5 / 0 | 28 / 27 / 0 / 0 |
| lenet_mx1 | PACKAGED, ready for the board host | 200 MHz | 1.762 ns (met) | 3929 / 4030 / 28.5 / 0 | 3803 / 3638 / 27 / 0 |
| lenet_mx10 | PACKAGED, ready for the board host | 200 MHz | 1.357 ns (met) | 4951 / 4754 / 29.5 / 0 | 4824 / 4362 / 28 / 0 |
| lenet_mx10_null | PACKAGED, ready for the board host | 200 MHz | 3.041 ns (met) | 190 / 444 / 1 / 0 | 39 / 37 / 0 / 0 |
| lenet_mx190 | PACKAGED, ready for the board host | 200 MHz | 1.434 ns (met) | 11244 / 9403 / 26 / 0 | 11118 / 9011 / 24.5 / 0 |
| lenet_mx190_null | PACKAGED, ready for the board host | 200 MHz | 3.216 ns (met) | 181 / 434 / 1 / 0 | 28 / 27 / 0 / 0 |
| lenet_mx1_null | PACKAGED, ready for the board host | 200 MHz | 2.834 ns (met) | 185 / 445 / 1 / 0 | 31 / 38 / 0 / 0 |
| rml_common | not started | | | | |
| rml_finn | PACKAGED, ready for the board host | 200 MHz | 0.370 ns (met) | 141058 / 179555 / 288.5 / 1212 | 140834 / 179052 / 276.5 / 1212 |
| rml_finn_null | PACKAGED, ready for the board host | 200 MHz | 2.728 ns (met) | 289 / 507 / 11.5 / 0 | 138 / 119 / 4 / 0 |
| rml_ours | PACKAGED, ready for the board host | 200 MHz | 0.527 ns (met) | 111648 / 104443 / 171.5 / 156 | 111420 / 103972 / 159.5 / 156 |
| rml_ours_null | PACKAGED, ready for the board host | 200 MHz | 2.881 ns (met) | 287 / 507 / 11.5 / 0 | 136 / 119 / 4 / 0 |
| rv_common | not started | | | | |
| rv_csr | PACKAGED, ready for the board host | 400 MHz | 0.129 ns (met) | 1547 / 1278 / 2 / 4 | 1405 / 879 / 2 / 4 |
| rv_csr_null | PACKAGED, ready for the board host | 400 MHz | 1.124 ns (met) | 150 / 432 / 0 / 0 | 14 / 14 / 0 / 0 |
| rv_mac | PACKAGED, ready for the board host | 400 MHz | 0.188 ns (met) | 1560 / 1279 / 4 / 4 | 1419 / 880 / 4 / 4 |
| rv_mac_i | PACKAGED, ready for the board host | 400 MHz | 0.320 ns (met) | 1095 / 950 / 4 / 0 | 954 / 551 / 4 / 0 |
| rv_mac_i_null | PACKAGED, ready for the board host | 400 MHz | 1.250 ns (met) | 164 / 430 / 0 / 0 | 20 / 12 / 0 / 0 |
| rv_mac_null | PACKAGED, ready for the board host | 400 MHz | 1.277 ns (met) | 164 / 430 / 0 / 0 | 20 / 12 / 0 / 0 |

## Notes (hand-written, appended to STATUS.md by scripts/status.py)

Order of work: unsw_ours, unsw_ours_null, jsc_ours_null, jsc_finn, jsc_finn_null, unsw_finn, unsw_finn_null,
rv_dense, rv_dense_null, rv_ours, rv_ours_null. A null build needs its design built first (it takes its clock).

How to run: `scripts/start.sh <design>` (one detached service per chain, or `scripts/start.sh -q "a b c"` for several
in a row), `scripts/wait.sh <design|queue>`, logs in `logs/chain_<design>.log`. Never start a chain for jsc_ours.
Do not edit scripts/*.sh, harness/sim/run_sim.sh or the harness RTL while a chain is running.

Decisions taken in batch 2 (2026-12-10):
- Program: fw 1.1 = the fw 1.0 that ran on the board + "a PMIC page that does not exist is not counted in
  I2C_ERRORS and is printed as NA" (pwr_sensors.c only). Built once (build/_fw, from unsw_ours) and the SAME ELF is
  copied into every package as long as psu_init.tcl is byte-identical (it is identical to jsc_ours's).
- Null builds (`<name>_null`, design id ...N): harness/dut_wrap_null.sv + NULL_MODE of pwr_harness.sv. Stimulus ROM
  and registers run at the real rate into an empty DONT_TOUCH module; the checker is fed with the expected data
  itself (same toggling as behind the real design, 0 mismatches). So the unchanged program prints RESULT=PASS for a
  null build; it does not need to know that it is one.
- UNSW stimulus (unsw_ours and unsw_finn): 256 rows drawn with seed 2026 from the 2000 verified rows
  (designs/unsw_ours/rows.txt), because the first 256 rows of the sorted test set are one class and toggle a third
  fewer input bits.
- jsc_finn: expected = integer network (reproduces FINN's reference vector); unsw_finn: expected = FINN's
  step_streamline.onnx via qonnx (inputs bipolar, 600 x int2 = -2 / +1).
- rv_dense / rv_ours: board image designs/rv_common/board.c (deploy.c with the inputs of 8 real test vectors in
  the program memory instead of the input port), built in docker riscv-soft:1 with the deployed options (deploy.c
  rebuilt that way is byte-identical to the deployed fw.bin). MEM_WORDS as deployed (2048 / 3072). The processor
  runs only in the ACT phase (reset otherwise) and restarts there; expected = 40 words from kernels/*/vectors.bin.

State at 2026-12-10 03:28: all 11 packages of batch 2 are packaged; no bpwr-zcu104 unit is running.
- unsw_finn accepts two beats every 21 cycles (190 frames per 2000 cycles in simulation), not one per cycle; its null
  build uses NULL_IN_PERIOD2=21 (573 vs 570 frames in simulation). No FRAMES_PER_MCYCLE expectation is set for it.
- rv_dense_null / rv_ours_null emit checker beats about 5 % faster than the processors (126 vs 120 frames).
- NOT started: the two transformer packages (pareto/rml/build_dense, build_1of4_ft4) and their null builds.

Batch 3 (2026-12-10, RadioML transformers; all 11 packages of batch 2 have passed on the board with fw 1.1):
- rml_finn = pareto/rml/build_dense, rml_ours = pareto/rml/build_1of4_ft4 (+ _null builds). Design source of the
  BUILD: FINN's own OOC implementation, written as a funcsim netlist from finn_design_routed.dcp
  (designs/rml_common/export_netlist.tcl -> designs/<d>/netlist/). Design source of the harness SIMULATIONS: the
  RTL of the stitched IP (SIM_FILELIST=sim_srcs.txt, SIM_LIBS for the HLS floating-point cores; new optional keys of
  gen_cfg.py / run_sim.sh, empty for the earlier packages, which are unchanged). Gate-level simulation of the IP is
  far too slow (> 40 min for 23k cycles), so POSTROUTE=0 for these four packages.
- build_dense's FINN_TMP was cleaned: designs/rml_common/prep_rtl.py reassembles its RTL from output/stitched_ip,
  regenerates the MVAU/Thresholding memory files with FINN's generate_hdl and (regen_hls.py) the HLS ROM files by
  running csynth again. Checked on build_1of4_ft4, whose files exist: every regenerated .dat file is byte-identical
  (designs/rml_ours/rtl_regen_check_report.txt); for build_dense every regenerated wrapper / HLS Verilog file equals
  the build's (designs/rml_finn/rtl_prep_report.txt).
- Stimulus: 4 frames (inp.npy + the first 3 samples of accuracy/rml/eval2000.npz), 8192 x 32-bit beats in block
  RAM; expected = 96 INT8 beats from the RTL simulation (designs/rml_common/tb_stitched.sv,
  run_stitched_sim.sh, make_vectors.py; results in designs/<d>/functional_check.txt).
- Wrappers: designs/rml_common/dut_wrap_framebuf.sv (real builds) and dut_wrap_null_framebuf.sv (null builds; 24
  output beats per frame, one every 48 cycles, as the designs; harness/dut_wrap_null.sv would give one per input beat).
  Both put designs/rml_common/rml_framebuf.sv in front: a two-frame FIFO (xpm_fifo_sync, 4 BRAM) that passes whole
  frames only, one every 2304 cycles (the designs' steady-state frame interval), see the next two points.
- rml_ours: paced RTL simulation deterministic (4 passes identical), no X, no assertion; 29 of 96 scores 1-3 LSB off
  FINN's Python model (HLS attention), same class in all 4 frames. expected_1of4.npy belongs to build_1of4 (older
  weights). Unpaced, once the design back-pressures its input (frame 15 of 16 back to back), MVAU_rtl_0 reports
  "Overflowing output queue" and the outputs become X: hence the frame buffer.
- rml_finn: the RTL simulation shows a FINN RTL bug: MVAU_rtl_1 (and the other SIMD=96 MVAUs) report "Overflowing
  output queue" under back-pressure (mvu.sv PIPELINE_DEPTH = 3 + clog2(SIMD) + 1 = 11, but mvu_vvu_axi.sv sizes the
  output queue for 3 + clog2(SIMD+1) = 10 in flight; equal only for power-of-two SIMD), unknown values reach the
  output, and results depend on the history. Paced (frame buffer) the assertion still fires but the results are
  reproducible (no X, every repetition of a frame equal); harness simulations real / neg PASS with that.
- 07:20 the rml_ours / rml_ours_null packages built at 06:35-06:42 (input not paced) were NOT valid and were deleted: a long
  RTL simulation (16 frames back to back) shows unknown outputs once the design back-pressures its input
  (build/rml_ours/funcheck/rtl_4pass.txt), which happens in every long ACT phase on the board. Do not run them;
  they are being rebuilt with the frame buffer / pacer of rml_finn (designs/rml_common/rml_framebuf.sv).

State at 2026-12-10 11:40: rml_ours, rml_ours_null, rml_finn, rml_finn_null PACKAGED (all 200 MHz, timing met; rebuilt
07:44-11:36 with the frame buffer); no bpwr-zcu104 unit running. On the board: FRAMES_PER_MCYCLE should be about
10417 (24 output beats per 2304 cycles; not set as a criterion); rml_finn's check is "board equals RTL simulation"
of a design with a known overflow (see its README section 7); a mismatch there is a property of the build, not of
the harness. Gate-level equality of the OOC netlists with the RTL was not simulated (too slow); POSTROUTE=0 for the two
real builds (the null builds have their post-route simulation).
Kept for re-simulation: build/rml_finn/rtl (regenerated memory files, patched sources) and build/rml_finn/hlsregen
(HLS ROM files only); designs/rml_ours/rtl_srcs.txt points into pareto/rml/build_1of4_ft4/FINN_TMP.

Batch 4 (2026-12-18, RISC-V kernels of the JSC main-table model L_d1w8g_a4_s90, all 400 MHz, fw 1.1, same harness):
- rv_mac (RVM1) = deploy/Lmac on the RV32IM core (hw/rv_soc.v + hw/rv_core.vh); rv_mac_i (RVI1) = deploy/Lmac_i on the
  RV32I core without multiplier / divider, compiled for rv32i (source: the deployed deploy/Lmac_i/viv_src/rv_soc_flat.v,
  hw_rv32i/rv_core.vh inlined, so no include path can pick the RV32IM core). Both straight-line kernels have no mul at all,
  so the two run the same instruction count (same word times); only the core differs. MEM_WORDS 3072 as deployed.
- rv_csr (RVC1) = the pointer-walked CSR loop kernel (kernels/L_d1w8g_a4_s90_csrp, emit_csr.py csrp) on RV32IM; it was
  never deployed (no fw.bin to compare); MEM_WORDS 2048 (deploy.c alone would fit 1024, the board image needs 1180 words).
- build_fw.sh: new cases rv_mac, rv_mac_i, rv_csr (MARCH, DEPRT per case; the old cases build as before). deploy.c rebuilt
  is byte-identical to deploy/Lmac/fw.bin and deploy/Lmac_i/fw.bin (Lmac was linked without rt.c).
- SIM_* and NULL_OUT_PERIOD from the cycle of every output word (designs/rv_common/wordtimes/, Verilator; the same method
  gives rv_ours's 1728): one round = 40 words, self-test = 5 words. Mean word period rv_mac / rv_mac_i 1509.5, rv_csr 7084.9
  cycles (rv_ours 1728.25).
