# Board power measurements (paper, Table I)

Method (ZCU104): each design is loaded bare-metal over JTAG inside a measurement harness (`zcu104/harness`): stimulus
ROM with 256 real test vectors, output checker, DUT clock from an MMCM behind a clock gate. The PS program reads the
on-board INA226 (U183, 12 V board input, through PS I2C1 and the TCA9548 at 0x74) at about 20 Hz in three phases of 5 s,
three rounds: IDLE (DUT clock gated off), CLK (clock on, inputs static), ACT (one test vector per cycle). Reported:
ACT minus IDLE at the 12 V input, so regulator losses are included. Runs are done by the session on the board host;
logs come back to `zcu104/results/`. The IRPS5401 rail telemetry is too coarse (VCCINT POUT steps of
0.25 W) and is kept for reference only. A null build (same harness, DUT removed) is measured per design to subtract
the harness.

| Design and run | Clock | DUT frames checked | Mismatches | DUT ACT − IDLE (mW) | Null ACT − IDLE (mW) | Paired difference (mW) | UART logs (DUT / null) |
|---|---:|---:|---:|---:|---:|---:|---|
| JSC Ours, initial run | 500 MHz | 7,950,000,826 | 0 | 337.9 | — | — | jsc_ours_20261210T013744Z.log |
| JSC Ours, paired run | 500 MHz | 7,950,000,738 | 0 | 338.8 | 96.8 | 242.0 | jsc_ours_20261210T024012Z.log / jsc_ours_null_20261210T023900Z.log |
| UNSW-NB15 Ours, paired run | 500 MHz | 7,950,000,893 | 0 | 265.4 | 226.0 | 39.4 | unsw_ours_20261210T024237Z.log / unsw_ours_null_20261210T024125Z.log |

Each paired run used the immediately preceding matching null image. Differences use the firmware's reported ACT − IDLE values. The package log checker passed on all five logs, including the 1,000,000 checked frames per million active cycles criterion.

Vivado estimate for the JSC Ours bitstream (vectorless): DUT 0.211 W, harness 0.038 W, clocking 0.113 W.
| JSC Ours null (harness only) | 500 MHz | – | 0 | 10,863.7 | 10,889.8 | 10,960.5 | 96.8 (96.4 / 97.4 / 96.6) | – | jsc_ours_null_20261210T023900Z.log |
| JSC Ours, repeat right after its null | 500 MHz | – | 0 | – | – | – | 338.8 (339.1 / 339.9 / 337.4) | 96.8 → design 242.0 mW | jsc_ours_20261210T024012Z.log |
| UNSW-NB15 Ours null | 500 MHz | – | 0 | – | – | – | 226.0 (226.4 / 225.2 / 226.6) | – | unsw_ours_null_20261210T024125Z.log |
| UNSW-NB15 Ours (uh565_s8p2) | 500 MHz | – | 0 | – | – | – | 265.4 (264.7 / 265.8 / 265.8) | 226.0 → design 39.4 mW | unsw_ours_20261210T024237Z.log |
| JSC FINN null | 200 MHz | – | 0 | 10,854.0 | 10,866.8 | 10,886.5 | 32.5 | – | jsc_finn_null_* |
| JSC FINN dense (D_w8a4_dense) | 200 MHz | 1,590,000,297 | 0 | 10,873.9 | 11,191.5 | 14,299.7 | 3,425.8 | 32.5 → design 3,393 mW | jsc_finn_* |
| RISC-V dense null | 400 MHz | – | 0 | 10,846.6 | 10,854.4 | 10,854.9 | 8.3 | – | rv_dense_null_* |
| RISC-V dense | 400 MHz | 192,765 | 0 | 10,842.3 | 10,868.4 | 10,892.7 | 50.4 | 8.3 → design 42 mW | rv_dense_* |
| UNSW-NB15 FINN null | 500 MHz | – | 0 | 10,861.0 | 10,928.1 | 10,976.3 | 115.3 | – | unsw_finn_null_* |
| UNSW-NB15 FINN (archived original FINN build) | 500 MHz | 722,727,353 | 0 | 10,864.0 | 11,236.5 | 11,387.1 | 523.1 | 115.3 → design 408 mW | unsw_finn_* |
| RISC-V ours null | 400 MHz | – | 0 | 10,841.1 | 10,848.3 | 10,848.7 | 7.6 | – | rv_ours_null_* |
| RISC-V ours | 400 MHz | 3,680,010 | 0 | 10,844.2 | 10,871.3 | 10,903.8 | 59.6 | 7.6 → design 52 mW | rv_ours_* |
| RadioML transformer Ours null (same frame buffer and pacer, no design) | 200 MHz | – | 0 | 10,846.4 | 10,857.1 | 10,879.4 | 33.0 (33.6 / 35.0 / 30.3) | – | rml_ours_null_20261210T103339Z.log |
| RadioML transformer Ours (pareto/rml/build_1of4_ft4) | 200 MHz | 1,380,211 (33,125,064 output beats, 24 per frame) | 0 | 10,877.5 | 12,273.4 | 15,836.9 | 4,959.4 (4,964.5 / 4,957.4 / 4,956.4) | 33.0 → design 4,926 mW | rml_ours_20261210T103451Z.log |
| RadioML transformer FINN null (same frame buffer and pacer, no design) | 200 MHz | – | 0 | 10,851.3 | 10,863.0 | 10,884.8 | 33.5 (33.7 / 32.7 / 34.2) | – | rml_finn_null_20261210T123219Z.log |
| RadioML transformer FINN dense (pareto/rml/build_dense) — **checker FAILED** | 200 MHz | 1,380,211 (33,125,064 output beats) | **8,971,367 of 33,125,064 beats = 26 of every 96** | 10,904.3 | 13,604.7 | 19,394.9 | 8,490.6 (8,494.9 / 8,487.6 / 8,489.2) | 33.5 → design 8,457 mW | rml_finn_20261210T123331Z.log |

Transformer runs (2026-12-10): the design is fed whole frames from a frame buffer, one frame every 2304 clock cycles
(its own frame interval; 86.8 k frames/s at 200 MHz), with 4 test frames cycled. The expected outputs are those of the
RTL simulation of the stitched IP fed the same way (`zcu104/designs/rml_ours/functional_check.txt`): 29 of the 96
scores are 1 to 3 LSB off FINN's Python model (HLS attention), the class is the same in all 4 frames. Fed back to back
instead, the RTL simulation of both transformer builds runs into FINN's MVU assertion "Overflowing output queue" once
the design back-pressures its input, and the outputs become unknown; the board packages therefore pace the input.
Of the 4.93 W, 1.39 W is present with the clock running and no input (CLK − IDLE), 3.56 W is added under load.
The IRPS5401 VCCINT reading of the ACT phase is exactly 6000.0 mW in all samples (clipped or quantised), so the rail
values are not used; the INA226 12 V values are. IDLE drifted by 27 mW over the three rounds of the design run (board
warming up after the load); ACT − IDLE of the three rounds agrees within 8 mW. Table I held 4.7 W (Vivado estimate).

FINN dense transformer (rml_finn), 2026-12-10: the run completed at the full frame rate (FRAMES_PER_MCYCLE 10417, as
for Ours), but the checker reports mismatches: 2,990,457 / 2,990,460 / 2,990,450 beats in the three rounds, exactly
26 of every 96 expected beats (the 4 test frames x 24 scores), first bad beat 9 in every round. SELFTEST_INJECT (bit 0
of every expected beat inverted) found 3,908 of 41,688 beats equal = 9 of 96: nine of the 26 scores differ from the
reference only in the least significant bit. Deterministic and independent of the board temperature, so a functional
difference between the board (FINN's routed out-of-context netlist) and the reference (RTL simulation of the
stitched IP, reassembled because the build's FINN_TMP had been cleaned), not a timing failure. This build triggers
FINN's MVU "Overflowing output queue" assertion even with paced input (MVAU_rtl_1..6, SIMD 96 / 384), and its RTL
simulation is itself 1 to 6 LSB off the Python model in 33 of 96 scores. Which side is right is not known yet; a
gate-level simulation of the netlist with the same input was started 2026-12-10 12:40
(`zcu104/build/rml_finn/funcheck/netlist_paced2304.txt`, service bpwr-zcu104-rml-finn-netlist-paced).
Power: 8,490.6 − 33.5 = 8,457 mW (2.70 W with the clock only, 5.79 W added under load; rounds within 7 mW). All
layers process every frame at the full rate, so the value is the power of this design at this workload, but its
outputs are NOT verified. Table I held 8.9 W (Vivado estimate). FINN / Ours = 1.72 (estimates: 1.89).

## U55C (ResNet-18, CIFAR-100)

Method (set up 2026-12-10): the two ResNet-18 builds (`paper_builds/r18_1of4_ft` = Ours, `paper_builds/r18_dense` = FINN)
are taken from their out-of-context checkpoint through FINN's Alveo flow (`paper_builds/run_u55c.sh`, platform
xilinx_u55c_gen3x16_xdma_3_202210_1, kernel clock 200 MHz): input DMA kernel, network kernel, output DMA kernel.
`u55c/scripts/host.py` (pyxrt) loads the xclbin, puts the 10000 CIFAR-100 test images on the card (normalised float32,
NHWC, the stream the hardware partition expects after the Transpose of dataflow_parent.onnx) and runs passes over the
test set for about 60 s; every output vector (100 float32 scores) is compared with the Python execution of the build's
`step_resnet_streamline.onnx` (`u55c/scripts/gen_ref.py`, `u55c/data/<build>_ref.txt`). The board host samples the card
input power at about 10 Hz and runs each design once, under its lock and temperature limits. Phases: 20 s loaded and
idle, about 60 s active, 20 s idle. Baseline: a null xclbin (`paper_builds/r18_null_u55c`: the same two DMA kernels,
connected to each other, no network), so that the design value includes the design's clock network, as on the ZCU104.

Build notes:
- r18_1of4_ft_u55c: node IPs and kernel packaging 00:49–03:54, v++ link 03:54–04:56 (routed, kernel clock kept at 200 MHz;
  auto frequency scaling reported 206.1 MHz). The flow then failed in its last packaging step only because this machine
  has no XRT (`XILINX_XRT` pointed to a missing xclbinutil); completed with `v++ ... --from_step xclbinutil` and
  `XILINX_XRT` unset (Vitis' own xclbinutil), 13 s. xclbin: `paper_builds/r18_1of4_ft_u55c/output/bitfile/finn-accel.xclbin`.
- r18_dense_u55c (FINN): node IPs and kernel packaging 04:56–08:10, v++ link 08:10–09:28 (routed, kernel clock kept at
  200 MHz; auto frequency scaling reported 208.5 MHz), same xclbinutil completion, 13 s. Kernel interfaces identical to
  the Ours xclbin. Inside the shell the design adds 84,231 LUT, 1,403 block RAM tiles and 69 URAM to the null build
  (out of context: 84,376 LUT). xclbin: `paper_builds/r18_dense_u55c/output/bitfile/finn-accel.xclbin`
  (sha256 a3d476b4…, UUID 27e83294-10c1-c3f9-ab02-7c7a40ab69d1). Package `u55c/r18_finn/` sent to the board host 09:30.

U55C board runs (card input power from the management function's sensors, about 10 Hz, 12 V PEX + 12 V AUX + 3.3 V PEX;
means over each window with 2 s trimmed at both ends; files in `u55c/results/`):

| Run | Kernel clock | Frames checked | Mismatches | Frames/s on board | Before load (host's parked xclbin) | Loaded, idle | Active | Active − loaded idle | Files |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ResNet-18 Ours (r18_1of4_ft) | 200 MHz | 30,000 (3 passes over the 10,000 test images) | 0 (all score vectors bit-identical to the reference; top-1 on board 73.44 %) | 508.5 | 19.84 W | 22.23 W | 23.04 W (sd 0.06) | 0.82 W | r18_ours_20261210T073626Z.{log,csv,summary.txt} |
| ResNet-18 FINN (r18_dense) | 200 MHz | 30,000 (3 passes over the 10,000 test images) | 0 (all score vectors bit-identical to the reference; top-1 on board 70.84 %) | 508.5 | 19.83 W | 24.47 W | 26.94 W (sd 0.09) | 2.47 W | r18_finn_20261210T102528Z.{log,csv,summary.txt} |
| Null xclbin (two DMA kernels, no network) | 200 MHz | 3,790,000 (379 copies of the stimulus through the DMAs at 779 MB/s; first and last copy compared) | 0 | – | 19.85 W | 19.85 W | 19.96 W (sd 0.02) | 0.11 W | r18_null_20261210T082504Z.{log,csv,summary.txt} |

Notes: VCCINT alone rises by 0.77 W from idle to active. The loaded idle value is 2.4 W above the host's parked xclbin
(another project's design), so the baseline for the table is the null xclbin (same DMA kernels and memory connections),
not the parked design. On the card the design runs at 200 MHz (508.5 frames/s); Table I of the paper quotes frames/s at
the out-of-context Fmax (271 MHz), which the design does not reach inside the shell (v++ reported 206.1 MHz).

Design power on the U55C = card power with the design active minus card power with the null xclbin loaded and idle
(19.847 W, which equals the host's parked xclbin):

| Design | Active (W) | Null, loaded idle (W) | **Design (W)** | of which present when loaded and idle | of which added under load | Table I before |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 Ours | 23.042 | 19.847 | **3.20** | 2.38 | 0.82 | 6.0 (Vivado estimate of total power) |
| ResNet-18 FINN | 26.940 | 19.847 | **7.09** | 4.63 | 2.47 | 10.0 (Vivado estimate of total power) |

The DMA traffic of a network run (6.25 MB/s) is 1/125 of the null run's 779 MB/s, which costs 0.114 W: under 1 mW, ignored.
Sensor resolution: about 12 mW on the 12 V rails (current in mA).

All three rows are computed with the same script from the CSV files (window from the PHASE time stamps of the log, 2 s
trimmed at both ends); the board host's own summary gives 26.943 W for the FINN active window (3 mW more, below the
sensor resolution). FINN / Ours = 2.22 in design power (Vivado's estimates gave 1.7).

Both designs run at the same rate on the card, 508.5 frames/s: FINN's estimate gives 393,216 cycles per frame for both
builds (same folding of the slowest layers; N:M folding does not change the cycles per frame), which is 508.6 frames/s
at 200 MHz, and 10,000 frames take 19.661 s plus the pipeline latency (measured 19.666 s). It is the networks' own
rate, not a DMA or host limit (the null run moves 125 times more data through the same DMAs).
Table I of the paper, W column of the two ResNet-18 rows: 7.09 and 3.20 since 2026-12-10;
its Latency and FPS columns are still at the out-of-context Fmax (212 and 271 MHz: 540 and 690 frames/s).
