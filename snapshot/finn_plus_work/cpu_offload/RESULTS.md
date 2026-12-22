# CPU offload of a JSC MLP through da4ml and Clava (2026-12-08)

Goal: check that a network the toolchain prepares for the FPGA can be offloaded, bit-exact, to a CPU through Clava,
and what the da4ml optimisation (zero weights removed, shared subexpressions, shift-adds) is worth there.

Platform: Intel Core Ultra 7 265K, one core (taskset -c 19), g++ 11.4 -O3 -march=native. 20,000 JSC test inputs x 50
repetitions = 1,000,000 inferences per run; three runs, median. Every output is compared with the integer network.

| JSC model (16-64-32-32-5) | test acc. | weights / nonzero | dense C, ns per inference | da4ml graph via Clava, ns per inference | operations of the da4ml graph |
|---|---|---|---|---|---|
| dense W8A4 (`D_w8a4_dense`, --sp 0) | 76.75% | 4,256 / 4,209 | 607.7 (601.8 / 607.7 / 610.2) | 1,027.3 (1,026.6 / 1,027.3 / 1,027.4) | 4,049 |
| 90% sparse W8A4, the design of Table I (`L_d1w8g_a4_s90`) | 74.78% | 4,256 / 425 | 521.0 (513.3 / 521.0 / 521.9) | **71.4** (71.3 / 71.4 / 71.7) | 659 |
| same model on the FPGA (ZCU104, 2 ns target) | 74.78% | | | 17.7 ns latency, 564 MFPS | 1,854 LUTs |

Errors against the integer network: 0 of 20,000 for every kernel (dense C, da4ml native C, and da4ml ap_fixed C++).

Reading: on the CPU the da4ml graph of the sparse model is 7.3x faster than dense C of the same model and 8.5x faster
than dense C of the dense model (2.0 points less accuracy), and it computes exactly what the FPGA design computes. For
the dense model the scalar adder graph is 1.7x slower than the vectorised dense loops: the execution style has to be
chosen per target and per sparsity, which is what the toolchain's cost model is for.

## Flow

1. `make_kernels.py NET kernels`: the integer network as dense C (`dense.h`, every weight incl. zeros), test vectors and
   reference outputs (`vectors.bin`), and the fused graph solved by da4ml (alkaid, FINN+ DA-core options, as
   `jsc/gen.py`), checked bit-exact against numpy on 20,000 inputs, emitted by alkaid's HLSModel as Vitis C++ (`da/`).
2. `emit_c.py kernels/NET`: the same da4ml graph as native-integer C (`da_native.h`), one line per operation of alkaid's
   reference interpreter, values scaled by 2^F. Needed because Clava 3.5.3 cannot parse the ap_fixed templates
   (NullPointerException in its AST builder on bench.cc with jsc_da.hh).
3. Clava 3.5.3 (`offload.js`, run in Docker image `clava-cpu:3.5.3`, node:22-trixie, because Clava's bundled clang
   needs glibc >= 2.38 and the host has 2.35): removes `#pragma HLS` and inserts Clava's Timer (C++ chrono, ns)
   around the measured loops of `run_dense` / `run_dan`; woven code in `woven/<L|D>/<L|D>/`.
4. `g++ -O3 -march=native -std=c++17 -DHAVE_DAN -Iwoven/L/L woven/L/L/bench.cc -o bin/bench_L_clava`;
   `taskset -c 19 bin/bench_L_clava kernels/L_d1w8g_a4_s90/vectors.bin 50`.

Not done yet: a stronger dense baseline (ONNX Runtime / oneDNN int8), the ONNX branch of Clava (onnx-flow) on the
QONNX graph, and a RISC-V / CGRA target.

# RISC-V soft-core offload (2026-12-09, replaces the x86 rows in Table I of the HiPEAC paper)

Platform: PicoRV32 (YosysHQ, commit ef203c2) as RV32IM with barrel shifter, fast (DSP) multiplier, divider and 32-bit
cycle/instret counters (`riscv/hw/rv_core.vh`), memory with one cycle of read latency (block RAM). Firmware: gcc 14.2
(riscv64-unknown-elf, Debian trixie, image `riscv-soft:1`), `-march=rv32im_zicsr_zicntr -mabi=ilp32 -O3`, bare metal.
Cycles from Verilator 5.032 RTL simulation of the core over all 20,000 JSC test inputs; every output checked against
the integer network (0 errors for all four kernels). Resources, Fmax and power: place and route of the deployed SoC
(`riscv/hw/rv_soc.v`: core + block-RAM program memory sized to the one-kernel image incl. a 1 KB stack, 32-bit IO port)
on the ZCU104 (xczu7ev-2), 2.5 ns OOC target, vectorless power.

Flow: `emit_c.py kernels/NET --int32` (da4ml graph as int32 C; exact, checked on x86 on 20,000 inputs) ->
Clava 3.5.3 `riscv/offload_rv.js` (removes `#pragma HLS`, inserts rdcycle / rdinstret around the measured loops;
JAVA_TOOL_OPTIONS=-Xmx7g for the dense model's 4,049-op graph) -> gcc -> Verilator (`riscv/run_rv.sh TAG NET 20000`,
log `riscv/full_20k.log`). Clava prints GCC inline asm operands as `$0` and expands macros, so the counter helpers live
in `riscv/fw/rt.c` (not woven) and Clava weaves the real 20,000-sample vector header.

| kernel | cycles / inference | instructions | CPI | Fmax (SoC) | latency | FPS |
|---|---|---|---|---|---|---|
| dense model `D_w8a4_dense`, dense C | 155,206.8 | 28,214.6 | 5.50 | 434.2 MHz | 357.4 us | 2.80 k |
| dense model, da4ml graph via Clava (4,049 ops) | 121,433.2 | 22,996.8 | 5.28 | (434.2) | 279.7 us | 3.58 k |
| sparse model `L_d1w8g_a4_s90`, dense C | 155,337.1 | 28,260.6 | 5.50 | (432.2) | 359.5 us | 2.78 k |
| **sparse model, da4ml graph via Clava (659 ops), Table I "RISC-V, ours"** | **8,783.8** | 1,749.4 | 5.02 | 432.2 MHz | **20.33 us** | **49.2 k** |

Deployed SoC, post-route (`riscv/deploy/<Ddense|Lda>/ooc_2p5/`):

| image | image size | memory | LUT | FF | BRAM18 | DSP | WNS @ 2.5 ns | Fmax | power |
|---|---|---|---|---|---|---|---|---|---|
| Ddense (dense C of the dense model) | 7,360 B | 2,048 words | 1,403 | 811 | 4 (2 RAMB36) | 4 | +0.197 | 434.2 MHz | 0.650 W |
| Lda (da4ml graph of the sparse model) | 9,360 B | 3,072 words | 1,409 | 880 | 8 (4 RAMB36) | 4 | +0.186 | 432.2 MHz | 0.652 W |

A first try left the memory in LUTRAM (2,503 / 3,073 LUTs, 0 BRAM; `ooc_2p5_lutram/`) because the read register was
shared with the IO port; `rv_soc.v` now uses Vivado's byte-write block-RAM template, same one-cycle latency.

Reading: on the soft core the da4ml graph of the sparse model is 17.6x faster than dense C of the dense model (2.0
points less accuracy) and 17.7x faster than dense C of the same model; for the dense model the scalar adder graph is
only 1.3x faster than dense C. Same conclusion as on x86: the execution style has to be chosen per target and sparsity.

# Clava with the adder graph itself as input (2026-12-10)

Question: can Clava take da4ml's graph (not C written by another emitter) and produce the RISC-V kernel? Clava and the
other published packages of its group (lara, flow, onnx-flow, extended-task-graph, hoopa, clava-code-transforms, ...)
have no ready-made "dataflow graph in, C out" tool: Clava's input is C/C++ source, onnx-flow's input and output are
ONNX (plus JSON / DOT). A Clava script, however, can read any file and insert generated code, so the conversion can
live inside Clava.

Flow: `riscv/graph2c_rv.js` (Clava 3.5.3) reads the file da4ml writes (`kernels/NET/da/model/comb.json.gz`, plain
JSON: operands, opcode, shifts and value interval of each operation), generates one C statement per operation
(`riscv/da_graph.mjs`, a JavaScript port of `emit_c.py`) into the empty `da_fn()` of the skeleton
`riscv/fw/da_native_skeleton.h`, rebuilds the AST (Clang parses the generated kernel), then instruments the benchmark
as before. `riscv/run_rv_graph.sh L20k_g L_d1w8g_a4_s90 20000 L20k`.

Checks:
- the generator gives the same statements as `emit_c.py` for both models and both integer widths
  (664 / 664 for `L_d1w8g_a4_s90`, 4,054 / 4,054 for `D_w8a4_dense`, 0 different);
- for the Table I design (`L_d1w8g_a4_s90`, 659 operations) the RV32 firmware built from Clava's output is
  byte-identical to the one of the emit_c.py flow (`build/L20k/fw.bin`, 1,697,168 bytes, sha256 4c0ccd6df04a1bc3...),
  so the measured 8,783.8 cycles per inference and 0 errors over 20,000 inputs hold unchanged.

With this flow "Clava exports the adder graph as C code for a RISC-V core" describes what runs. The instrumentation
(cycle counters) is for the measurement only; the deployed image does not need it.
