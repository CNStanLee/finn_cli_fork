# FINN+ issue 草稿（由你提交）

2026-12-05 整理。以下问题都是这次 ResNet-18 构建和 FIFO 定深改动中遇到的。我只是在本地起草，没有在上游做任何操作。

- 行号对应 FINN+ `dev` 的 `792439fbd`，也就是我们功能分支的基点。
- 2026-12-03 的最新 `dev`（`b873bcdd9`）上，这些问题依然存在。
- 提交前我在上游 tracker 里搜过重复：
  - 没有与 1–6 重复的 issue。
  - 相关的有两个：
    - **#296**：讨论稳态判断。里面提到 live 定深用“paced source”，仿真用“back-to-back input”。
    - **#323**（open PR）：把上游的解析式定深 `heuristic_analytical` 同步进 FINN+。它不需要仿真，但有两个已知限制：
      - 没有树模型的算子按透明处理。我们新加的稀疏和短索引 MVAU 就属于这类。
      - fork/join 的捷径 FIFO 会定小：测试里吞吐只有 53%，而 ResNet 正是这种结构。

  所以第 1 条提的时候应当引用这两个，并说明解析法暂时替代不了仿真法。

| # | 标题（简） | 类型 | 证据 | 建议 |
|---|---|---|---|---|
| 1 | 初始仿真的输入不限速，逐条缩小要跑几十小时 | 性能 | ResNet-18 实测 | 提。我们分支上有修复，可以附上 |
| 2 | 生成逐节点仿真的并行数按 `free` 内存算，实际成了串行 | 性能 | ResNet-18 实测 | 提 |
| 3 | `finn_xsi` 解析到编辑式安装的仓库，跟别的顶层模块不一致 | 开发体验 | 实测 | 可提，优先级低 |
| 4 | 不经 `finn` 命令行跑构建：导入就报错；设了 `FINN_BUILD_DIR` 后 HLS 报 Tcl 错误 | 缺陷 | 实测两种报错 | 提 |
| 5 | 整网仿真的节点进程等待时让出 CPU，和 Vivado 等 CPU 密集进程共用核时慢 9 倍 | 性能 | 12-08 ResNet-18 实测：同一仿真 120 对 1,058 周期/秒 | 提 |
| 6 | 几处代码小问题：`job_ticks` 没有用到；`LoggingEnabled` 默认是开的；同时是输入和输出的节点不设 ready | 代码整洁 | 读代码发现，第三点没有复现 | 可以合成一个 issue，也可以不提 |
| 7 | `fifo.sv` 深于 2028 的 FIFO（URAM 路径）在 Vivado 里综合不过 | 缺陷 | ResNet-18 两个构建各 40 个 FIFO 全部失败，已用最小例子复现 | 提。我们分支上有修复和测试，可以附上 |
| 8 | FIFO 定深把深度凑成整块 BRAM（如 262 → 2048），结果正好越过 2028，RTL 改用 URAM | 资源 | ResNet-18 实测 | 提，可以和 7 合在一起 |
| 9 | HLS 注意力算子在 Vitis HLS 2022.2 下综合不过（SCHED 204-42） | 缺陷 | RadioML transformer 实测，单节点复现 | 提。我们分支上有一行的修复，可以附上 |
| 10 | `estimated_latency_ns` 是逐节点周期之和，比 RTL 仿真的延迟大 9–23 倍 | 估计精度 | ResNet-18、MobileNet-V1 实测对比 | 可提，或只改文档 |
| 11 | Vivado 打包单节点拼接 IP 时偶尔段错误，整个 BuildSimulation 在最后失败 | 健壮性 | RadioML 两次构建各一次 | 提，附上重试的修复 |
| 12 | HLS 注意力的 RTL 输出和它的 Python `execute_node` 不一致 | 正确性 | RadioML 两个构建，逐节点隔离：3–56% 的元素不同 | 提；先确认哪一边是想要的数值 |
| 13 | `verification_mean_atol` 默认 1e-3，输出差 1 个量化步长的设计也判失败 | 易用性 | RadioML：最大值位置一致、差 1–2 个步长，验证仍失败 | 提，可以和 12 合在一起 |
| 14 | 逐节点报告把深度卷积滑窗的输出顺序差异报成偏差 | 误报 | RadioML：滑窗 5,568/6,144 个元素“偏差”，接上池化后完全一致 | 可提，优先级低 |
| 15 | onnx-passes（不是 FINN+）：`ConvertRoundToThresholds` 把 Round 的平局一律进位，PyTorch 是四舍六入五成双；训练后的两个量化器尺度会恰好收敛成 1:2，平局随之大量出现 | 正确性 | RadioML 1:4 微调实测：位置编码加法入口 24% 的输入是精确的半整数，300 个样本里 23 个类别改变，导出时验证失败 | 提给 onnx-passes；它代码里已有 TODO |

第 1 条的 “Results” 已补上 TFC 对比和两个 ResNet-18 的重跑结果：FIFO 定深从推算的约 70 小时降到 7.3 小时（稠密）和 9.1 小时（1:4），两个都通过了不限速输入的最终验证，并完成了 OOC 布局布线（修复第 7 条之后）。

---

## 1. distributed_sim: the initial simulation feeds the input back-to-back, so the search shrinks multi-million-entry FIFOs one simulation at a time (≈70 h for a ResNet-18)

**Summary.** The initial node-connected simulation of `distributed_sim` drives the input valid all the time (`SingleNodeSimulation::initStreams`, the input node never deasserts it). Every FIFO in front of the slowest layer therefore takes up nearly all input frames the first layers can read during the run, and these peak occupancies are the starting depths of the search (`_safe_bram_starting_depth`, `simulation_connected.py:56`). The search then shrinks the FIFOs one at a time, with one whole-design simulation per tried depth (`_minimize_fifo_depth`/`_test_depth`, `simulation_connected.py:1466`, `:1533`). For a design with ~150 streams this makes the FIFO sizing take days.

**Observed** (dense ResNet-18 for CIFAR-100, W3A3, `target_fps: 500`, xcu55c, 5 ns; 147 dataflow nodes after DWC insertion, 155 streams; 20-core / 62 GB host, two builds of this size running at the same time):

| Phase | Time |
|---|---|
| Building the per-node simulations (147 nodes) | 6.6 h (see issue 2) |
| Initial node-connected simulation (2.87 M cycles) | 1.2 h |
| Search: 8 of 155 streams processed, 4 of them searched (5 simulations each, ≈14 min per simulation) | 4.7 h, extrapolated 60–70 h for all streams |

Peak occupancies of the initial simulation (`initial_fifo_sizes_sim_connected.json`):
`FMPadding_rtl_0` 2,514,676 · `DuplicateStreams_hls_0` 482,014 · `Thresholding_rtl_0` 328,041 · `StreamingDataWidthConverter_rtl_0` 272,135 · `StreamingDataWidthConverter_rtl_1` 182,115; 58 of the 155 streams above 32. At 500 FPS and 200 MHz one frame takes about 400 k cycles, so the 2.87 M-cycle run covers about 7 frames at the output, while the first FIFO holds ~700 frames of padded input.

Skipping the search is not an option either: the starting depths are the occupancies above.

**Context.**
- Upstream FINN's `largefifo_rtlsim` throttles the input by default (`fifosim_input_throttle=True`, one frame per slowest-layer cycles), so its high-water marks are the depths. FINN+ removed it in #187 together with `characterize`.
- #296 calls the input of the simulation "back-to-back", versus the paced source of live FIFO sizing.
- #323 brings in `heuristic_analytical` (no simulation). It does not replace a simulation here, though: operators without a tree model are treated as transparent, and fork/join shortcut FIFOs are under-sized (53 % throughput in `test_fifosizing_elementwise_join.py`), which is exactly the ResNet structure.

**Proposal** (implemented on a fork branch, `feature/fifosim-input-throttle`, can be opened as a PR):
1. `fifosim_input_throttle: bool = False`. The input node starts input frame *n* no earlier than *n · N* cycles, where N is the largest `get_exp_cycles()` of any node. This is a small change in `SingleNodeSimulation::runSingleCycle` and a new `input_interval` field in the `configure` payload. The unused `S_AXIS_Control::job_ticks` seems to have been meant for this.
2. `fifosim_minimize: bool = True`. When false, every FIFO keeps the peak occupancy of the (throttled) initial simulation: at least 32, rounded up to whole BRAM blocks as before. No search is run.
3. Unchanged: the search and the final validation simulation feed the input back-to-back, as a DMA does in hardware, and must reach the interval of the throttled initial simulation. Otherwise the build fails as before.

With both options the FIFO sizing of a large design is two whole-design simulations instead of several per FIFO.

**Results.**

TFC (the `test_fifosizing_linear` configuration, Pynq-Z1, 10 ns) through the `finn` CLI. Throttle: one frame per 7168 cycles (`MVAU_hls_0`).

| | search (default) | throttled, no search |
|---|---|---|
| FIFO depths that differ | `StreamingFIFO_rtl_3` 160, `_4` 32 | `_3` 101, `_4` 34 |
| total FIFO size (effective) | 0.836 KiB | 0.789 KiB |
| rtlsim interval (`step_measure_rtlsim_performance`, unthrottled input) | 7175 cycles | 7175 cycles |
| simulations after the initial one | search + validation | validation only |

TFC is too small to show the time saved: both sizings take ~22 min, almost all of it spent building the per-node simulations.

Dense ResNet-18 (the configuration above, `-n 1`, the same host, a second build of the same size running alongside). Throttle: one frame per 393,216 cycles (the slowest layer).

| | search (default) | throttled, no search |
|---|---|---|
| building the per-node simulations | 6.6 h | 6.2 h |
| initial node-connected simulation | 1.2 h (2.87 M cycles) | 0.46 h |
| search | 8 of 155 streams in 4.7 h, extrapolated 60–70 h | none |
| final validation simulation (back-to-back input) | not reached | 0.62 h, passed |
| FIFO sizing in total | ≈70 h (extrapolated) | 7.3 h |
| FIFO storage at the starting/peak depths (Σ depth × width) | 5.9 MiB | 199 KiB (264 KiB after rounding to BRAM blocks) |

The largest FIFOs at the initial simulation, unthrottled → throttled: `FMPadding_rtl_0` 2,514,676 → 2,964; `DuplicateStreams_hls_0` (shortcut) 482,014 → 36,048; `StreamingDataWidthConverter_rtl_0` 272,135 → 2,640. 58 of the 155 streams stay above 32 in both runs. The streams behind the slowest layer have the same peaks in both runs (e.g. `StreamingDataWidthConverter_rtl_34` 2,014).

The 1:4 sparse ResNet-18 (146 nodes, same settings, built alongside) took 9.1 h for the FIFO sizing: 6.8 h building the per-node simulations, 0.8 h initial simulation, 1.5 h final validation (passed). FIFO storage at the starting/peak depths: 5.9 MiB → 190 KiB (252 KiB after rounding). Both designs then completed stitched IP and out-of-context place and route (after the fix of issue 7).

The per-node build is now the bottleneck (issue 2).

---

## 2. BuildSimulation builds the per-node simulations one at a time because the worker count is derived from `free` memory

**Where.** `simulation_build.py:1311-1313` (non-SLURM path):
```python
synth_workers = min(
    max(1, cast("int", (psutil.virtual_memory().free / 1024 / 1024 / 1024) // 10)),
    int(os.environ.get("NUM_DEFAULT_WORKERS", len(self.model.graph.node))),
)
```
`psutil.virtual_memory().free` excludes the page cache. On a workstation that has run a few builds most of the memory is cache. On ours, `free -g` shows free 8 GiB, available 48 GiB and buff/cache 41 GiB. So `free // 10` is 0, the pool gets 1 worker, and `-n` / `NUM_DEFAULT_WORKERS` has no effect.

**Observed.** ResNet-18 above, `finn build ... -n 4`: the 147 node simulations finished one every ~2.4 min (each is a Vivado stitched-IP project plus xelab), 6.6 h in total. This branch does not log the chosen worker count (only the SLURM branch does), so this is not visible in the build log.

**Proposal.** Use `virtual_memory().available`, and respect the cgroup memory limit when it is lower. Log the worker count. The 10 GiB per worker could also be checked: one node's project is much smaller.

**Fix measured** (fork branch `feature/simbuild-available-memory`). The same ResNet-18, built again with the RTL MVU for every matrix layer, in a 25 GiB cgroup with `-n 2`: the log says `Using 2 workers (23 GiB of memory available)`, and the 147 node simulations took 3.4 h. With 1 worker they took 6.2 h for the dense HLS build and 6.8 h for the 1:4 build (146 nodes). A first attempt in a 22 GiB cgroup got 1 worker (19.6 GiB available, below 2 × 10 GiB). The two MobileNet-V1 builds (141 nodes each, 2 workers each, together in one 30 GiB cgroup) took 3.0 h and peaked at 26.3 GiB together, page cache included. So the 10 GiB per worker is generous by a factor of about two.

---

## 3. `finn_xsi` resolves to the editable install, while `finn-rtllib` and `custom_hls` resolve from `sys.path`

**Where.** `interface_utils.py:20` `resolve_module_path` (`importlib.import_module(name).__path__[0]`), used for the `finn_rtllib`, `finn_custom_hls` and `finn_xsi` settings defaults. Also `settings.py:29` `_get_finn_root` reads the editable install's `direct_url.json`.

**Observed.** FINN+ is installed editable from checkout A, and a build runs with `PYTHONPATH=B/src:B` (a second checkout or git worktree B). Then `finn`, `finn-rtllib` and `custom_hls` come from B, but `finn_xsi` comes from A:
- B's `finn_xsi/` directory is not the package itself (that is `finn_xsi/finn_xsi`), so the editable finder wins.
- The simulation backends are compiled from A's C++ sources, and changes to `finn_xsi` in B are silently ignored.
- `FINN_ROOT`, and with it the repository `settings.yaml` and `deps`, also come from A.

Adding `B/finn_xsi` to `PYTHONPATH` works around it, but B then also needs the built `xsi.so`.

**Proposal.** Resolve the top-level modules relative to the root of the `finn` package that is actually imported, or at least log the resolved `finn_xsi`, `finn-rtllib` and `custom_hls` paths at the start of a build.

---

## 4. Running a build from Python outside the `finn` CLI: import error, and with `FINN_BUILD_DIR` set an HLS Tcl error

**Observed.**
1. `import finn.builder.build_dataflow` raises `FINNUserError: Could not find global settings ...` at import time. `build_dataflow_steps.py:229` does `from finn.xsi import SimEngine`, and `finn.xsi.__getattr__` → `ensure_available()` → `get_settings()` runs on import.
2. With `FINN_BUILD_DIR` set, `_initialize_from_environment()` (`util/settings.py:16-42`) builds the settings with `auto_set_environment_vars=False`. The import then works, but `FINN_CUSTOM_HLS` and the other tool variables are never exported. `step_generate_hardware` fails in the first HLS node: `hls_syn_*.tcl` line 11 gives `no such variable (read trace on "::env(FINN_CUSTOM_HLS)")`, reported only as `HLS IP Generation failed`.

The environment fallback is meant for worker processes, which inherit the variables from a parent that exported them. In a fresh script nobody exported them.

**Proposal.**
- Export the tool variables when they are missing from the environment.
- Or document an `initialize_settings()` for scripts, and check the variables before launching HLS/Vivado with a clear message.
- Also consider importing `SimEngine` lazily in `build_dataflow_steps`.

---

## 5. Node-connected simulation yields on every wait; on cores shared with CPU-bound processes it slows down ~9x

**Where.** `InterprocessCommunicationChannel.hpp:187-196`, `:217-227`: every exchange of ready/valid spins with `pause` and calls `std::this_thread::yield()` every `MAX_SPIN_WAIT = 100` spins (line 26). Each node is one process, pinned round-robin to the available CPUs (`simulation.py:254`), and the nodes advance in lock step, one exchange per clock cycle with each neighbour.

**Measured.** ResNet-18 (U55C build, 145 node processes on 14 cores), the final validation simulation of FIFO sizing. While Vivado jobs of other builds ran on the same 14 cores, the design advanced at **120 cycles/s**; after moving the Vivado processes to 4 other cores (`taskset`), the same simulation ran at **1,058 cycles/s**, with no other change. The initial simulation of the same design had taken 7.4 h under these conditions, against 47 min on 2026-12-05 for a design of the same structure. A 4-layer MLP (UNSW-NB15) needed 4.5 h of FIFO sizing next to other builds.

**Why.** With CFS, a yielding process gives its core to the next runnable task; a CPU-bound process (Vivado) then runs for a full slice before the node process is scheduled again, and the lock step propagates the delay to every node.

**Suggestions.** Block (futex or condition variable) after the spin budget instead of yielding; or pin the node processes to cores that the build reserves, and document that synthesis or other simulations must not run on them; at least log the simulated cycles/s, so that a slow run is visible (the initial simulation logs nothing for hours).

---

## 6. Small code observations (finn_xsi)

- `S_AXIS_Control::job_ticks` / `await_iter` (`AXIS_Control.h:70-71`) are set (`Simulation.hpp:77` passes `job_size` for both) but never read; the throttle that the comment "throttle if job_size < job_ticks" describes does not exist.
- `rtlsim_config.hpp.template:12`: `LoggingEnabled = true`, while the comment says "Turned off by default". Every node then opens `ready_log.txt` / `valid_log.txt` in its directory; nothing writes to them, so they stay empty.
- `SingleNodeSimulation::initStreams` (`Simulation.hpp:178-188`): `if constexpr (FirstNode) ... else if constexpr (LastNode)`. A node that is both the input and the output node would never get its output ready set. This was found by reading the code and has not been reproduced: a one-node design may not reach this path.

---

## 7. fifo.sv: FIFOs deeper than 2028 entries (the URAM path) fail out-of-context synthesis with Synth 8-521

**Where.** `finn-rtllib/fifo/hdl/fifo.sv`. The `auto` RAM style picks `"ultra"` above 2028 entries (line 85–90), and the URAM path buffers its output through a recursive instance `fifo #(.DEPTH(QDEPTH+1), .DATA_WIDTH(DATA_WIDTH)) outq` (line 426). `DEPTH` and `DATA_WIDTH` (lines 37–38) have no default values.

**Observed.** Vivado 2022.2. Both ResNet-18 builds above (dense and 1:4 sparse) failed in `step_out_of_context_synthesis` after 13 h:
```
ERROR: [Synth 8-521] parameter assignment could not be resolved to a constant [.../finn-rtllib/fifo/hdl/fifo.sv:37]
ERROR: [Synth 8-6156] failed synthesizing module 'fifo' [.../finn-rtllib/fifo/hdl/fifo.sv:36]
ERROR: [Synth 8-6156] failed synthesizing module 'StreamingFIFO_rtl_2' [...]
```
Exactly the FIFOs deeper than 2028 failed: 40 of 40 in each build (depths 2048 to 36,864, widths 8 to 72). None of the shallower ones failed. RTL simulation (xsim, used by FIFO sizing) accepts the module, so the error only shows in synthesis.

**Minimal reproduction.**
```tcl
read_verilog -sv finn-rtllib/fifo/hdl/fifo.sv
synth_design -rtl -top fifo -part xcu55c-fsvh2892-2L-e -mode out_of_context -generic DEPTH=4096 -generic DATA_WIDTH=8
```
fails with the same error. A literal `.DEPTH(17)` in the recursive instance only moves the error to `DATA_WIDTH` (line 38), so Vivado resolves no parameter passed to the recursive instance.

**Fix** (fork branch `feature/fifo-uram-elaboration`, can be opened as a PR). Give both parameters defaults (`DEPTH = 2`, `DATA_WIDTH = 1`); every instance sets them anyway. Elaboration then passes for every storage style. The branch adds `tests/fpgadataflow/test_fifo_elaboration.py` (marker `vivado`), which elaborates one depth per style: 17, 100, 1024, 2048 and 36,864 entries. Without the defaults, the URAM cases fail with Synth 8-521.

**Confirmed in full builds.** With the fix, the out-of-context synthesis of both ResNet-18 builds passed. Both MobileNet-V1 builds (U55C, about 500 FPS; dense and 1:4 sparse) have 10 FIFOs deeper than 2028 each, and both went through the whole flow on the first attempt, including out-of-context synthesis and place and route (8.1 h and 8.0 h).

---

## 8. FIFO sizing rounds depths above 256 to whole BRAM blocks, which moves small FIFOs just past the URAM threshold of fifo.sv

**Where.** `simulation_connected.py:1399-1407`. After sizing, every FIFO deeper than `max_qsrl_depth` (256) gets the largest depth that fits its BRAM block count (`calculate_bram_depth_range`). The comment says "partial blocks are not supported by Vivado HLS", but the FIFO is now the RTL `fifo.sv`, which chooses its storage by depth.

**Observed** (dense ResNet-18 above). `Thresholding_rtl_0`'s output stream peaks at 262 entries of 8 bit and becomes a FIFO of depth 2048 (one BRAM18 at 8 bit). `fifo.sv` puts anything above 2028 entries into URAM, so a 2 kbit buffer takes a whole URAM with a 4096-entry minimum. Only the rounding puts 19 of the 40 FIFOs of issue 7 above 2028 entries (17 of 40 in the 1:4 build). Their sized depths are 200–2000 entries, e.g. 3-bit streams of 400–700 entries that become 4096-entry FIFOs. In total the effective FIFO size grows from 208 KiB (sized depths) to 264 KiB (rounded).

**Proposal.**
- Round to the storage that `fifo.sv` (and `resource_models._resolve`) will actually pick for the rounded depth, or skip the rounding for the RTL FIFO.
- At least keep the rounded depth at or below 2028 when the unrounded depth would have used BRAM or LUTRAM.

---

## 9. HLS scaled dot-product attention fails in Vitis HLS 2022.2 with SCHED 204-42

**Where.** `src/finn/custom_op/fpgadataflow/hls/attention_hls.py`, `docompute()`. The generated top-level function constructs the operator as a local object, `Attention attention { act_qk_matmul, act_av_matmul, act_a_softmax, dequant_softmax };`, and then binds the threshold arrays of its activations with `#pragma HLS BIND_STORAGE ... type=ROM_2P impl=<ram_style_thresholds>`.

**Observed.** Vivado/Vitis HLS 2022.2 (README lists 2022.2 as supported), RadioML transformer of `finn-transformers` with the benchmark DUT configuration (`transformer.yml`, `transformer_folding.yml`: `ram_style_thresholds: block`), ZCU104 part. `step_generate_hardware` fails for all three attention nodes:
```
ERROR: [SCHED 204-42] Cannot implement 'store' operation ('attention_softmax_activation_m_thresholds_29_addr_31_write_ln227', deps/attention-hlslib/attention.hpp:227) of constant 0.120281 on array 'attention_softmax_activation_m_thresholds_29' with core 'ROM_2P_BRAM'.
```
The constructor copies the thresholds into the object's arrays every call, and 2022.2 does not turn those stores into ROM contents. With `impl=AUTO` it fails as well, with `SCHED 204-43: Cannot find a legal memory core for 'store' operation`. Estimates are unaffected, so this only shows when the hardware is generated.

**Fix** (fork branch `fix/attention-hls-static`, one line). Declare the object `static Attention attention {...}`: it is initialized once, the arrays become ROM contents, and the node synthesizes with 2022.2 (RadioML attention: interval 2092 cycles, 92 RAMB18, 30 DSP, 18.6k LUT). The object holds only constant thresholds besides the streams it processes per call, so a static instance does not change the behavior; the node-by-node RTL simulation of the RadioML build checks it (result to be added).

**Not checked.** Whether 2024.2 accepts the local object (presumably what CI uses).

---

## 10. `estimated_latency_ns` is the sum of the per-node cycles and overestimates the streaming latency 9–23×

**Where.** `estimate_network_performance.json` (`critical_path_cycles`, `estimated_latency_ns`), from `exp_cycles_per_layer` summed along the critical path.

**Observed** (U55C builds at about 500 FPS; latency from the whole-design simulation of FIFO sizing, cycles from the first input to the end of the first output frame):

| Design | Estimate (cycles) | Simulated (cycles) | Ratio |
|---|---|---|---|
| ResNet-18 dense, RTL MVU | 11,717,478 | 1,299,951 | 9.0× |
| ResNet-18 1:4 sparse | 11,176,758 | 1,262,328 | 8.9× |
| MobileNet-V1 dense | 15,995,927 | 901,923 | 17.7× |
| MobileNet-V1 1:4 sparse | 15,771,927 | 678,295 | 23.3× |

The sum assumes every node waits for its whole input frame before it starts, while in the stream a node starts after a few rows. The relative change between two designs is not reliable either: for MobileNet-V1 the estimate gives −1.4%, the simulation −25% (the classifier needs 32k instead of 256k cycles per frame in the sparse design; the estimate barely sees it among the summed frame times).

**Proposal.** Document the field as an upper bound, or estimate the latency from the first-output delay of each node (window fill for sliding windows, `MW/SIMD` for an MVAU) plus the frame time of the last node.



---

## 11. A random Vivado segfault while packaging one node's stitched IP fails the whole BuildSimulation

**Observed.** Vivado 2022.2, RadioML transformer, `step_generate_hardware` (per-node simulations, 2 workers per build, other Vivado jobs on the machine). Twice in about 140 node builds, Vivado crashed in `make_project.tcl` of a node's stitched IP, right after `INFO: [IP_Flow 19-8020] IPCACHE: runCacheChecks() calling threadPool finishWork()`:
```
rdiArgs.sh: line 312: 2206556 Segmentation fault (core dumped) "$RDI_PROG" "$@"
segfault in .../vivado -exec vivado -mode batch -source make_project.tcl, exiting...
FINNUserError: Call CreateStitchedIP prior to building the simulation for StreamingDataWidthConverter_rtl_4. wrapper_filename is set to ...
```
It hit a different node each time (`StreamingDataWidthConverter_rtl_4` in one build, `_rtl_3` in the other build of the next run; the same nodes built fine in the other runs), so it is not deterministic. The exception is raised inside a future; the pool goes on, and `_build_simulations_parallel` raises only when it collects all results, so the build fails after all other nodes have been built.

**Fix** (fork branch `fix/simbuild-retry`). Build a node once more from a fresh isolated model if its build raises a `FINNUserError`, with a warning. A configuration error then fails twice, which costs one extra node build.

**Not checked.** Whether 2024.2 crashes the same way; whether `general.maxThreads 1` for these small projects avoids it.

---

## 12. The RTL of the HLS scaled dot-product attention does not reproduce its Python `execute_node`

**Setup.** RadioML transformer (`finn-transformers`, 3 attention heads), built for the ZCU104 at 97.6k FPS, with the one-line fix of draft 9 (`static Attention attention`, which only changes when the threshold arrays are initialised). Node-by-node RTL simulation of the folded graph, each node fed the **Python reference of its inputs** (so that a node can only deviate by itself), compared with `execute_node` of the despecialized graph.

**Result.** Every node reproduces the Python reference exactly, except the three `ScaledDotProductAttention_hls` nodes:

| Model | Head 0 | Head 1 | Head 2 |
|---|---|---|---|
| dense, as distributed | 192 of 2048 elements, max 16 | 155, max 8 | 64, max 8 |
| 1:4 pruned, not retrained | 1,156, max 212 | 393, max 32 | 512, max 41 |

(Errors in units of the attention output.) In the whole design, this ends as a difference of 1–2 steps of the output quantizer in 4–7 of the 24 outputs, with the same argmax.

**Question.** Which of the two is the intended arithmetic (rounding of the softmax and of the intermediate thresholds)? If the RTL is right, the Python model should follow it, otherwise verification cannot distinguish a real error from this difference.

---

## 13. The default `verification_mean_atol = 1e-3` fails designs whose outputs differ by one quantizer step

`build_dataflow_config.py:647`. The transformer of draft 12 fails `verify_steps` although every output is within 1–2 steps of the output quantizer (step 0.0908) and the class is the same: the mean absolute error is 0.026 (dense) and 0.019 (1:4). Setting `verification_atol` alone does not help, the mean check stays at its default. Suggestion: express the default tolerance in steps of the output quantizer, or report the mean check separately with its threshold in the log so that the reason is obvious.

---

## 14. Node-wise report: a depthwise sliding window that emits a different element order is reported as deviating

`ConvolutionInputGenerator_rtl` with `depthwise=1`, kernel 1×64 over a 1×64 input, 96 channels, `SIMD=6`, in front of `Pool_hls` (global average). The node-wise report flags it (5,568 of 6,144 elements), but its output holds exactly the values of the Python model in another order, and `Pool_hls` fed the simulated window reproduces the Python reference exactly. Suggestion: compare such nodes after mapping to a common order, or mark layout-only differences in the report.

---

## 15. onnx-passes: `ConvertRoundToThresholds` rounds ties up, while Brevitas/PyTorch round half to even; trained scales converge to exact ties

Repository: onnx-passes (iksnagreb), `passes/streamline/thresholds.py`, the TODO at the `"Round"` thresholds (`np.arange(...) + 0.5`, compared with `>=`). This is a request to the onnx-passes maintainer, not to FINN+.

Observed on the RadioML transformer of finn-transformers (commit 3a21c22), fine-tuned for 20 epochs with a 1:4 weight mask, with all parameters trained:
- The learned threshold of the input quantizer of the positional-encoding add, 2.03181171 (signed 8 bit, scale = threshold/128), and that of the unsigned 8-bit ReLU quantizer in front of it (pooling with window 1 in between), 2.023875 (scale = threshold/255), end up with a scale ratio of exactly 1/2: 2.03181171 × 255/256 = 2.023875. The shipped model sits close to this point but off it (ratio 0.500057), and so does a dense model fine-tuned the same way (0.500001).
- At that ratio the add's input quantizer sees int/2. On the reference input, 1,493 of 6,144 values (24%) are exact half-integers in float32.
- `Round` (half to even) and the thresholds at k + 0.5 with `>=` disagree on half of those values: 767 elements differ by one step after `ConvertRoundToThresholds`. On 300 evaluation frames the logits change on 298 frames and the class on 23. The tolerance check of the pass fails, so the export stops.

Suggestion: for `Round`, compare with `>` at k + 0.5 for even k and with `>=` for odd k, e.g. by moving the thresholds of even k up by one ulp, or document that the threshold form rounds half up. Workaround on our side: fine-tune with the activation scales frozen at the shipped values.

