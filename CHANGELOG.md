# Changelog

The latest current work-in-progress version resides in `dev`, with `main` containing the last stable release.

The changelog lists mostly user-facing changes. For more detailed information please check out the pull requests or the wiki.

Entries marked with `(Xilinx)` are features pulled from AMD's upstream dev branch of FINN.

## Unreleased

### Added
- **Shallow weights of the sparse RTL MVU in distributed RAM**: build option `sparse_mvau_lutram_depth` (default 64, with `enable_sparse_mvau`): a sparse layer whose weights take at most that many words requests distributed RAM (`ram_style`), unless it asks for a certain memory, and is estimated so. Synthesis left to itself puts a wide memory into block RAM from 28 words on, which a layer folded for the lowest estimate avoided with twice the slots. Layers with few cycles per input vector now fold as far as the throughput target allows
- **Reordered inputs for the sparse RTL MVU**: a layer whose weights hold N:M along the lanes at a stride that its `SIMD` is a multiple of can reorder its inputs in blocks of lanes (`sfcsr_reorder`, `finn.util.sfcsr.lane_block_order`), so that every multiplier slot stays full at a wider folding than the weights were pruned for. Build option `sparse_mvau_reorder` (default on, with `enable_sparse_mvau`) judges every folding in both orders
- **Sparse RTL MVU in the transformer flow**: with `enable_sparse_mvau` and a throughput target, `transformer_adhoc.step_set_folding` turns the layers with sparse weights into the sparse RTL MVU after its folding YAML has been applied, folded anew for the cycles per frame the network achieved, as `step_target_fps_parallelization` does (shared in `build_dataflow_steps.specialize_sparse_mvau_for_target`). The sparse layers keep the `resType` the YAML gives the dense `MVAU_rtl`: `dsp` gives them DSP multipliers, `auto` or `lut` LUT multipliers. On the RadioML transformer with lane-aligned 1:4 weights (ZCU104, 97.6k FPS) six of the eight linear layers switch, and the estimate goes from 85.8k LUTs, 417 RAMB18 and 1,090 DSPs to 57.0k, 183 and 34
- **Import of HGQ models**: `finn.util.hgq_import.import_hgq_model` traces a model quantized with HGQ (`hgq2`, Keras 3; bit widths trained per weight and activation, wrapping fixed-point activations) with alkaid into one program, bit-exact to the Keras model, and returns a FINN+ model with one `FusedLayers_rtl` node that computes it, between the scaling of its fixed-point inputs and outputs to integers; `HGQ_BUILD_STEPS` builds it from the dataflow partition on. `FusedLayers_rtl` takes such a program (`program`, `in_frac`, `out_frac`; `da_codegen.program_to_string`, `build_program_core`), and `program_model` wraps any program traced with alkaid. See "Models quantized with HGQ" in [finn-rtllib/mvu_da/README.md](finn-rtllib/mvu_da/README.md)
- **Constant adders in adder graphs**: the offset that a shift activation adds to a matrix product, and the negation behind it, are merged into the adders next to them (`da_codegen._merge_constant_adders`; comparisons with a threshold, which need the sign alone, stay as they are), and those that remain count for the pipeline depth. Both were taken to cost no logic and no delay before, so that a stage could hold two adders and a saturation and missed a 2 ns clock. Fused layers get a delay budget per stage of their own (`DA_FUSED_LATENCY_CUTOFF_PER_NS`)
- **Constant biases in fused adder graphs**: `FuseUnrolledLayers` also takes an `ElementwiseAdd` of one integer constant per channel into the fused node (`layer_kinds: add`), such as the bias of the last layer, which no thresholds absorb; before, it stayed a node of its own behind the fused one
- **Unrolling by the cost of the fused adder graph**: with `da_mvau_unroll` and `fuse_unrolled_layers`, `UnrollFusedSegments` chooses the layers to unroll for a whole chain of layers instead of one by one: the streams between two fused layers and the Thresholding nodes inside a fused run do not count any more, only the streams at its two ends (build option `da_mvau_unroll_fused`, default on). Runs of layers become one fused adder graph that the comparison layer by layer left folded
- **Fused unrolled layers**: build option `fuse_unrolled_layers` (with `enable_da_mvau`) fuses every chain of consecutive fully unrolled layers, MVAUs on the distributed-arithmetic core and the Thresholding nodes between and after them, into one `FusedLayers_rtl` node (`FuseUnrolledLayers`) that computes the whole chain in one pipelined adder graph: the solver shares subexpressions across the layers, pipeline registers go only where the clock target needs them, and the streams, FIFOs and flow control between the layers disappear. A threshold layer whose thresholds are equally spaced by a power of two becomes an offset, a shift and a saturation instead of comparators (`finn.custom_op.fpgadataflow.rtl.da_codegen.threshold_shifts`); other threshold layers become comparators with a thermometer-to-binary encoder. The node reuses the stream wrapper of the DA core; `build_fused_core` and `fused_cost_estimate` in `da_codegen` work without ONNX. With `estimate_reports`, the build writes `fused_layers.json`. See "Fused unrolled layers" in [finn-rtllib/mvu_da/README.md](finn-rtllib/mvu_da/README.md)
- **Lane N:M masks for training sparse layers**: `finn.util.lane_nm` prunes and checks the weights of a linear or convolution layer, as a training framework holds them, to N:M sparsity along the lanes of the folded layer, the pattern with which the sparse RTL MVU pads no slot and takes `N/M` of the dense cycles: `apply_lane_nm_` after every optimizer step (torch, on the device of the weights), `lane_nm_mask`, `check_lane_nm` (pattern, density and the share of busy slots for every SIMD that divides the stride) and `default_stride` (the largest stride within `mvau_wwidth_max`). With `enable_sparse_mvau`, the estimate reports include `lane_nm_report.json` (analysis pass `finn.analysis.fpgadataflow.lane_nm_report`): for every MVAU the finest lane N:M pattern of its weights at its SIMD and the share of busy slots at its folding. See "Training weights for it" in [finn-rtllib/mvu_sfcsr/README.md](finn-rtllib/mvu_sfcsr/README.md)
- **Short indices for the sparse RTL MVU**: with `sfcsr_short_index` an `MVAU_rtl` with `weight_format=sfcsr` stores a weight with the place of its input word in a window of input words instead of its index among all `MW/SIMD` of them, if that takes fewer bits of weight memory (`finn.util.sfcsr.cheapest_sfcsr_window`); every row group then spends the same beats on each window in turn, at most the input words per input vector or `sfcsr_max_beats`, and the core counts the windows (`WINDOW`, `WINDOW_BEATS` of `mvu_sfcsr_axi.sv`). N:M sparsity along the lanes of the folded layer (N of every M inputs kept among the inputs `l, l+S, l+2S, ...` of an output, `SIMD` dividing `S`) gets indices of `clog2(M*S/SIMD)` bits and no padded slot. Weights that have lost some of these N weights are padded. Weights without such a pattern keep their full indices. Build option `sparse_mvau_short_index` (default on, with `enable_sparse_mvau`): when the sparse layers are folded for the lowest estimated resources, a layer may take the cycles of the throughput target for its short indices, and every folding is judged with every window that saves index bits (`finn.util.sfcsr.sfcsr_windows`) and gets the cheapest (`sfcsr_short_index=2` with `sfcsr_window`). A short window makes the weight memory narrow and deep and a long one wide and shallow, so the one with the fewest bits is not always the cheapest, and a layer could cost more when it was given more cycles
- **Build option `da_mvau_unroll`**: with `enable_da_mvau` and a folding derived from `target_fps`, `SpecializeDAMVAU` also unrolls a folded MVAU into the distributed-arithmetic RTL MVU if its adder graph is estimated to take fewer resources than the layer as it is, dense or on the sparse RTL MVU. A zero weight costs nothing in an adder graph, and the solver gives its cost before any synthesis, so that layers with few nonzero weights lose their weight memory and take one cycle per input vector
- **Regrouped rows for the sparse RTL MVU**: with `sfcsr_regroup` an `MVAU_rtl` with `weight_format=sfcsr` computes every row at its position but in the row group that suits it, with the rows of every position sorted by the beats they need (`finn.util.sfcsr.sfcsr_row_groups`), and puts its results back into order. Rows with many nonzero weights then share a row group instead of every row group waiting for its fullest row, which takes fewer beats: fewer cycles at a fixed folding, fewer multipliers and less weight memory for a folding derived from `target_fps`. `enable_sparse_mvau` uses it wherever it saves beats (build option `sparse_mvau_regroup`, default on)
- MVAU microbenchmark DUT: `weight_format: sfcsr` (with `backend: rtl`, `mem_mode: internal_decoupled`) builds the sparse RTL MVU, and every run with non-bipolar weights logs the SF-CSR beats of its weights next to the steps of the dense schedule (`sfcsr_beats`, `dense_steps` in `dut_info.json`); config `ci/cfg/microbenchmark_sparse.yml` compares the sparse core with the DSP-based RTL MVAU and the HLS MVAU on identical matrices. The LUT estimate of the sparse core is fitted to this sweep
- **Sparsity-aware folding**: with `enable_sparse_mvau` and a folding derived from `target_fps`, the layers with sparse weights are folded anew for the sparse RTL MVU after `SetFolding`: each gets the folding with the lowest estimated resources (LUTs, memories and DSPs) that keeps it within the cycles per frame of the network (`finn.util.sfcsr.cheapest_sfcsr_folding`), and is only switched if the sparse variant is not estimated to need more than the dense layer, so that the network keeps its throughput with fewer resources. `sparse_mvau_min_speedup` now is the required gain in multiplier time (multipliers times cycles per input vector), which at a fixed folding is the cycle reduction as before
- **Bipolar activations for the sparse RTL MVU**: `MVAU_rtl` with `weight_format=sfcsr` accepts `BIPOLAR` activations (single bits standing for -1 and +1) next to integer ones, so that `enable_sparse_mvau` also covers layers behind a bipolar activation, such as the first layer of the cybersecurity MLP
- **Build option `enable_sparse_mvau`**: after the folding has been applied, `SpecializeSparseMVAU` switches every `MVAU_hls`/`MVAU_rtl` with on-chip weights and standalone thresholds to the sparse RTL MVU if its weights in SF-CSR form take at least `sparse_mvau_min_speedup` (default 2) times fewer cycles per input vector than the dense schedule. The folding is never changed, and the option is off by default
- **Sparse RTL MVU on SF-CSR weights**: `MVAU_rtl` with `weight_format=sfcsr` (`mem_mode=internal_decoupled`, standalone thresholds) keeps the `PE x SIMD` multipliers of a folded layer but only stores and processes the nonzero weights, so that a layer with sparse constant weights takes `max(MW/SIMD, beats)` instead of `(MH/PE) * (MW/SIMD)` cycles per input vector at the same folding. The weight memory holds the weights in SF-CSR form (`finn.util.sfcsr`: per slot a weight and the index of its input word, one beat per memory word), the core `finn-rtllib/mvu_sfcsr` reads the input words from per-lane memories with two banks. Opt-in per layer in the folding config, see `finn-rtllib/mvu_sfcsr/README.md`
- **Throttled FIFO sizing without the search**: two options for the `distributed_sim` FIFO sizing. `fifosim_input_throttle` feeds the input of the initial simulation at the rate of the slowest layer (one frame per largest expected cycle count, as upstream FINN's `largefifo_rtlsim`), so that the FIFOs in front of that layer no longer take up most of the input frames. `fifosim_minimize: false` then keeps the peak occupancy of that simulation for every FIFO (at least 32, whole BRAM blocks) instead of shrinking the FIFOs one at a time with a whole-design simulation per tried depth. The final validation simulation, run as before, feeds the input unthrottled and must reach the throughput of the throttled simulation. On large designs this replaces a search of several whole-design simulations per FIFO by two simulations in total
- **Distributed-arithmetic RTL MVU**: `MVAU_rtl` with `mem_mode=internal_embedded` compiles a fully unrolled constant weight matrix (`SIMD=MW`, `PE=MH`) into a pipelined, multiplier-free adder graph with the `alkaid` package (formerly `da4ml`: CSD recoding, cross-output subexpression sharing, exact per-node bit widths), wrapped in FINN's AXI-stream protocol without any HLS. Opt-in via the build config option `enable_da_mvau` (switches every MVAU that the folding already unrolls fully, without changing the folding) or per layer via `preferred_impl_style: rtl` + `mem_mode: internal_embedded` (+ `resType: lut`, standalone thresholds); `SetFolding` unrolls such layers automatically. New node attributes `da_hard_dc`, `da_latency_cutoff`, `da_ternary_fuse` and the result attributes `da_cost`/`da_adders`/`da_depth`/`da_latency_cycles`, which also feed the LUT estimate. See [finn-rtllib/mvu_da/README.md](finn-rtllib/mvu_da/README.md). New dependency: `alkaid` (LGPL-3.0, pinned); generated cores carry an attribution notice and the license texts for the copied alkaid Verilog primitives
- MVAU microbenchmark DUT: `backend: rtl` with `mem_mode: internal_embedded` builds the distributed-arithmetic core, and every fully unrolled experiment logs the alkaid cost of its weights (`da_cost`, `da_adders`, `da_depth` in `dut_info.json`); configs `ci/cfg/microbenchmark_da_baseline.yml` and `ci/cfg/microbenchmark_da.yml`
- **Offline evaluation of QoR model sets on end2end builds**: every build writes `qor_node_features.json` (op_type, backend, operator and feature row of each hardware node) next to its estimate reports; the manual job `QoR End2End Models` of a regression pipeline (`ci/qor/end2end_models.py`) predicts resources and power of every node from those rows with the default, transformer, symbolic and TabPFN model sets and compares them with post-synthesis and measured values per operator and per design, with the provenance of every model
- Typed errors for models that FINN+ cannot build, so that tools can tell why and where a model was rejected: `FINNUnsupportedOpError` (a node without hardware mapping or implementation, raised by `SpecializeLayers` and by `step_create_dataflow_partition` for unmapped nodes in between hardware layers) and `FINNFoldingError` (an illegal or unachievable folding) are `FINNUserError`s that carry the `node_name` and `op_type` of the offending node. The new analysis passes `unmapped_layer_report` (every unmapped node with its position relative to the hardware layers) and `folding_violations` (every node with an illegal folding, based on the new `HWCustomOp.check_folding`) report the same without building. `SetFolding` records the op types it cannot fold and the achieved cycles per frame (`unhandled_op_types`, `achieved_cycles_per_frame`) and raises a `FINNFoldingError` for them with `strict=True` (eki-project#310)
- **Microbenchmarks for more operators**: single-operator microbenchmark DUTs (`finn.benchmarking.dut.*`, base class `MicrobenchDUT`) and QoR feature specs for Thresholding, ConvolutionInputGenerator (SWG), VVAU, StreamingFIFO, StreamingDataWidthConverter, Pool, FMPadding and elementwise Add/Mul in addition to the MVAU
- **Random sampling of microbenchmark configurations**: `mode: sample` config entries (and `finn bench --sample DUT:N`) draw new configurations from each DUT's parameter space and skip those already in the result database (`finn.benchmarking.sampling`, `finn.qor.params_key`); `ci/cfg/microbenchmark_sample_*.yml`, pipeline variables `SAMPLE_COUNT`/`SAMPLE_SEED`
- **Empirical DSP/BRAM/URAM estimation**: models for `metrics.synth.resources.{DSP,URAM}` and BRAM in 18K-block equivalents next to LUTs and power; zero-inflated targets are selected by MAE, only fitted with enough signal, and reported with MAE/zero hit rate in the fitting artifacts
- **Advanced QoR models** (`finn.qor.models`): log-target gradient boosting/MLP, an FT-Transformer style tabular transformer (torch) and PySR symbolic regression with Julia-free inference (sympy); model selection records fit/predict cost next to accuracy, `fit_estimators.py` gains `--regressors`/`--skip-regressors`/`--list-regressors`/`--subset`/`--set` and writes CV results, out-of-fold predictions and symbolic equations (Markdown/LaTeX/Pareto plot); new manual CI jobs `QoR Transformer` and `QoR Symbolic Regression`; new dependency `sympy`, optional extra `qor-symbolic` (`pysr`)
- **TabPFN as a QoR regressor**: `TabPFNRegressor` (`finn.qor.models.tabpfn`) wraps Prior Labs' pre-trained tabular transformer (default checkpoint TabPFN-3.5, staged by hand, never downloaded) with ordinal-encoded categoricals, log-target option and weight-free pickles that re-fit from the stored context; evaluated by the new manual CI job `QoR TabPFN`, a Slurm GPU job (pipeline variables `QOR_GPU_SLURM_PARTITION`, `QOR_GPU_SLURM_GRES`, `TABPFN_MODEL_DIR`) that stores no models
- **Benchmark artifact exchange via the cluster fileshare**: per-run reports and bitstreams are exchanged between the build, measurement and collection runners through `FINN_BENCH_EXCHANGE_DIR` (`finn.benchmarking.exchange`) instead of GitLab artifacts; new `Exchange Cleanup` CI job with `EXCHANGE_RETENTION_DAYS`/`KEEP_EXCHANGE_DEPLOY` that removes the bitstreams only after the measurements passed, keeping failed measurements retryable
- **Microbenchmark flow hardening**: no RTL simulation and no Vivado power estimation in microbenchmark builds, 200 MHz as the default clock (`synth_clk_period_ns: 5`, now also a QoR feature), post-route WNS recorded and timing failures dropped by the database loader, per-experiment power metrics with `dyn_<rail>` = load - idle as the power target (the collector previously logged idle or load power depending on the directory order), DUT hierarchy lookup anchored to the partition-prefixed node name, and `validate()` rules for every build failure class seen in the first sampled pipelines
- **MVAU sampler rejects SIMD < MW/1024 for HLS**: `MVAU_hls` asserts this folding requirement at code generation, so the microbenchmark validate rule now excludes such configurations instead of failing the build
- **MVAU PE=1 filter is date-gated**: the database loader drops RTL MVAU runs with PE=1 only if they were collected before the instrumentation checksum fix (PR #124, 2025-10-17); newer runs measure correctly and stay in the dataset
- **Collection open-file limit**: the collection job raises its soft open-file limit to the hard limit; dvc/dulwich leak pack-file descriptors across per-run experiment saves and a 174-run collection died with `Too many open files`
- **No DVC experiments for microbenchmarks**: sampled runs and the smoke config set `store_results_in_dvc_experiment: false`, the collection job passes `--no-dvc-experiments` for microbenchmark configs (also covers re-collected older runs); the collector then skips the experiment save and the reference comparison, and the job skips the DVC pull, experiment fetch and push (the database on the share is the only input of the model fitting)
- **Re-collection without rebuilding**: `COLLECT_PIPELINE_ID=<bench child id>` on a manual pipeline runs only `Result Collection` and the QoR jobs on that pipeline's exchange directory (experiments and database entries keep the builds' pipeline id; `DONE` markers now record the build commit)
- **Time limit for tool calls**: `FINN_TOOL_TIMEOUT_S` (read by `launch_process_helper`) bounds every Vitis HLS / Vivado call and terminates the tool's whole process group when exceeded; microbenchmark builds set it to 2 h (`TOOL_TIMEOUT_S`, config parameter `tool_timeout_s`) after one sampled MVAU_hls spent a day in HLS and blocked its Slurm array task
- **Self-contained result collection**: the `Result Collection` jobs create their own venv (dvc, dvclive, matplotlib, yaml) instead of using the runner's system Python, whose packages an OS upgrade of the runner had silently broken

### Changed
- **Threshold memories in the estimates**: `Thresholding_rtl` without depth triggers is estimated with the memories that synthesis chooses on UltraScale+ (block RAM from 1024 bits on) and its comparators, so that the choice between folded and fused layers counts the block RAM of standalone thresholds
- **LUT estimates of fused adder graphs and of the sparse MVU**: a fused graph is estimated from the widths of its adders (`da_luts`, `adder_graph_luts`: 0.91 to 1.23 of the placed LUTs of 15 cores, up to 1.39 for five tiny ones) instead of alkaid's cost (0.82 to 1.74), and the sparse MVU with a LUT per result bit for products of up to six input bits, which it overestimated by up to 55 %. Both decide between folded and unrolled layers at a given `target_fps`
- **Shallow weight memories in distributed RAM**: with `ram_style: auto` on UltraScale+ the resource estimates of `MVAU_hls` and `MVAU_rtl` (dense and sparse) now follow the memory that synthesis infers (`memstream_in_lutram`, fitted to out-of-context runs) instead of counting block RAM at any depth, so that `target_fps` foldings, the sparse MVU and the distributed-arithmetic MVU are compared at their real cost. The generated memstream asks for distributed RAM in the same cases, and `memstream.sv` rounds the depth of a distributed RAM up to a power of two (up to 128 words): 24 words of 961 bits took 3384 LUTs, 32 words take 1939
- `Bench (Extended)`, which runs on every push to `dev`, builds and measures a random sample of 20 new configurations per operator microbenchmark (`microbenchmark_sample_all`) instead of the fixed grids `microbenchmark_basic`, `microbenchmark_da` and `microbenchmark_da_baseline`; the grids stay in `ci/cfg` and are started by hand with `MANUAL_CFG_PATH`. No microbenchmark result is held against `ci_known_good`: sampling and smoke configs track no DVC experiments, the distributed-arithmetic grids keep theirs and are compared without enforcement (`collect.py --no-enforce-comparison`)
- MVAU microbenchmark DUT on the `MicrobenchDUT` base keeps the distributed-arithmetic variant: grid runs that stop at out-of-context synthesis are not bound by the instrumentation shell's stream limits, `rtlsim_performance` in `generate_outputs` adds the performance simulation, embedded HLS weight tiles beyond the HLS integer width are valid for grids while the sampler keeps its previous bound (`MicrobenchDUT.sampling_constraint`), and the empirical estimation leaves `MVAU_rtl` nodes with embedded weights to the analytical estimate because the database has no samples of that core
- The manual `QoR Transformer`, `QoR Symbolic Regression` and `QoR TabPFN` jobs store their models as separate sets (`transformer/`, `symbolic/`, `tabpfn/` under the model directory, always the latest fit) instead of evaluating only; builds keep loading the base directory
- Regression measurements record a 3 s idle baseline before the instrumentation experiment, so the offline evaluation can compare the summed node power estimates with the measured dynamic power (previously only the load power was available)
- **QoR model store decision on current data**: `ci/qor/fit_estimators.py` compares a new model against the stored model's pipeline re-fitted and cross-validated on the current database instead of against the score recorded when it was stored, so a model trained on more samples is no longer rejected for a marginally lower historical number
- Microbenchmark samples pin the memstream `ram_cascade_height` to 0 (the mapping the database was collected with) so that resource figures stay comparable across the cascade-height rule
- A folding that cannot be implemented (e.g. a `PE` that does not divide the number of channels of an MVAU, VVAU, sliding window generator, padding, pooling, stream duplication or label selection layer) fails at the end of `step_apply_folding_config` with a `FINNFoldingError` that lists all affected nodes, instead of an assertion during code generation or FIFO insertion. Estimate-only builds, which used to report estimates for such a folding, fail as well (eki-project#310)
- The CI test suite runs representative subsets of its five largest test grids by default: `test_fpgadataflow_thresholding` (HLS rtlsim cases), `test_elementwise_binary_operation_stitched_ip`, `test_requant_rtl` (stitched-IP cases), `test_fpgadataflow_rtl_mvau` and the multi-FPGA `test_partitioning`. Together they took 370 of the suite's 520 worker-hours; the subsets take about 90. The remaining combinations carry the `xslow` marker, which the `quick`, `quicktest_ci` and `full_ci` variants deselect and `pytest -m xslow` selects (eki-project#326)
- **Faster microbenchmark sampling**: microbenchmark builds request 16 cores / 64 GB / 16 FINN workers (= parallel Vivado synthesis runs) per Slurm array task (pipeline variables `MICROBENCH_CPU_CORES`, `MICROBENCH_MEM`, `MICROBENCH_FINN_WORKERS`) instead of the regression request, their per-tool-call time limit drops from 2 h to 1 h, and the board measures them with 5 s idle / 5 s load phases sampled at 5 Hz instead of 10 s / 20 s at 1 Hz (`PAF.interval` in the experiment config); a retried `Measurement` job skips the runs it already measured
- **Faster board measurements**: `ci/measure.py` keeps one experiment manager process per job (`experiment_manager.py --serve`), unpacks packages and writes reports in `/dev/shm` (`FINN_BENCH_SCRATCH_DIR` overrides), the manager loads the overlay once per package for all experiments with the same parameters, the xlsx export of the power recordings is opt-in (`PAF.save_xlsx`), the microbenchmark phases are 3 s instead of 5 s, and the manager and the instrumentation driver stamp their log lines with elapsed seconds
- **Local bench artifacts are optional**: the run parameter `save_local_artifacts` (`always` (default), `on_failure`, `never`) controls whether a bench run copies its build output and zipped FINN tmp dir into the local artifact directory; microbenchmark samples default to `on_failure`, which removes ~180 files and ~100 MB per successful run (~250 GB and 540k files per 1800-run pipeline) that nothing downstream reads

### Fixed
- The HLS scaled dot-product attention operator synthesizes with Vitis HLS 2022.2: the generated top-level function keeps the attention object `static`, so that its thresholds are copied in once and the arrays bound as `ROM_2P` take no stores (Vitis HLS 2022.2 failed with `SCHED 204-42` on the RadioML transformer)
- `BuildSimulation` (FIFO sizing with `distributed_sim`) built the per-node simulations one at a time on workstations: outside Slurm its worker count came from `psutil.virtual_memory().free`, which leaves out the page cache and is a few GiB on a machine that has run a few builds, so `-n`/`NUM_DEFAULT_WORKERS` had no effect. It now uses the available memory, or less if a cgroup memory limit (container, systemd scope) leaves less, and logs the worker count
- `BuildSimulation` builds the simulation of a node once more if the first attempt fails, instead of failing the build after all other nodes: Vivado 2022.2 occasionally segfaults in its IP cache check while packaging the stitched IP of a node (twice in about 140 node builds of the RadioML transformer), which left the node without a wrapper
- RTL FIFOs deeper than 2028 entries (the URAM path of `finn-rtllib/fifo/hdl/fifo.sv`, which the `auto` RAM style picks above that depth) failed out-of-context synthesis in Vivado with `Synth 8-521 parameter assignment could not be resolved to a constant`: the recursive output-queue instance needs defaults for `DEPTH` and `DATA_WIDTH`. Simulation was not affected. FIFO sizing that rounds to whole BRAM blocks produces such depths (2048 for an 8-bit stream); a ResNet-18 had 40 of them. New Vivado elaboration test per storage style
- The multi-DNN CI experiments (`multi_dnn`, `multi_dnn_mvau`) build again and are measured on the RFSoC4x2 board that supports partial reconfiguration (runner tag `rfsoc4x2`, selectable for any bench config with `MEASUREMENT_RUNNER_TAG`). Weight-switching NodeContainers with a `Thresholding_rtl` reference no longer fail code generation, partial-reconfiguration builds no longer fail in `step_synthesize_bitfile` for lack of the stitched IP's finn-rtllib repositories, and the VGG-10 co-location folding configs no longer set attributes that `Thresholding_rtl` does not have. FIFO configs that still name the retired `impl_style=vivado` load again, with the RTL FIFO and a warning (eki-project#328)
- Partial reconfiguration hung at the second switch of the reconfigurable module: the DFX wrapper sent data before the pipelined reset (`reset_pipeline_stages`) of the freshly configured body had passed, which lost its first two beats. It now waits for that reset (`RESET_LATENCY`, set by the build). The DFX and weight-switching wrappers also let their body drain when the input stops (the last frames of a batch stayed inside) and no longer cost an idle cycle per frame. All multi-DNN wrappers forward the tUSER of the frame that leaves their body instead of the last one that entered, so a downstream reconfigurable or weight-switching stage no longer switches one frame early when a stage holds several frames. The HLS layers of every reconfigurable module no longer share one HLS IP (and with it the weights of one module): the FIFO-sizing simulation keeps the module's node-name prefix (`BuildSimulation(node_name_prefix=...)`). The driver's multi-DNN experiment flags points whose pipeline stalls, reports the switching frequency F_mux, loads RM 0 again before every point and sweeps the mux interval for selectable weights as well (eki-project#328)
- The merged JUnit report of the CI test suite counted a test that failed on both of its attempts as passed: pytest-rerunfailures 16 writes the first attempt without a result element and the merge preferred it over the final failure. Entries of one testcase in one report are now resolved in order, the last attempt counts. The separate rerun of crashed tests after the main run is removed: it never ran a test (it passed dotted module names as node ids, which pytest does not resolve), and pytest-rerunfailures already retries a test whose worker crashed (eki-project#326)
- `StreamlinePlus` never terminated on a `Transpose` followed by a scalar `Mul` that nothing downstream absorbs: `MoveTransposePastEltwise` and `MoveScalarLinearPastInvariants` moved the two past each other forever. The Transpose is no longer moved past scalar constants, the graph input/output shapes survive the reordering, and the join movers handle a join of a tensor with itself (eki-project#321)
- `MoveMulPastJoinAdd` raised `ValueError: The truth value of an array ... is ambiguous` when the Mul constants in front of the join were per-channel arrays; they are now compared element-wise (eki-project#325)
- `finn run` crashed on start with `run() got an unexpected keyword argument 'num_default_workers'`; the deprecated command accepts the `--num-workers` option again

## 1.6.2 - 13.11.2026

### Added
- Reset pipeline for the Alveo and Zynq hardware kernels (`reset_pipeline_stages`, default 2): every dataflow node takes its reset from a register stage of its own instead of one register driving every node across the device (eki-project#301)
- Optional AXI-stream register slices in front of every node input that another node drives (`stream_register_slices`, off by default); on mobilenetv1 (U55C) they raise the clock by 3-8 % for about 8 % more LUTs and registers (eki-project#301)
- `vitis_opt_strategy` PERFORMANCE and PERFORMANCE_BEST also set the Vivado implementation directives of the link and synthesize the kernels with retiming (eki-project#301)
- The PYNQ driver validates accelerators on more datasets: Google Speech Commands v2 (`speechcommands`), GTSRB (`gtsrb`), the evaluation split of the RadioML transformer (`radioml_transformer`) and masked token prediction on TinyStories (`tinystories`); `scripts/prepare_validation_datasets.py` fetches them into the dataset directory (eki-project#290)
- Alveo builds warn when `step_synthesize_bitfile` is configured without `step_prepare_synthesis`, and a missing kernel XO file names the missing step instead of failing on the file (eki-project#258)

### Changed
- The transformer regression models are the current `main` of finn-transformers (`3a21c22`; radioml, vision and language reach 71 %, 66 % and 67 % top-1 instead of 39 %, 26 % and 39 %), with throughput targets and threshold memory styles adjusted to the wider models (eki-project#290)
- The CIFAR validation of the PYNQ driver normalizes the images for every accelerator with a float input, not only for CIFAR-100 (override with the `normalize` kwarg of `validate`) (eki-project#290)
- Pin `onnx-passes` to 0.4.1 (eki-project#288)
- `FMPadding_Pixel` is renamed to `InputDilation` (`InputDilation_hls`); models that still contain `FMPadding_Pixel` nodes have to be regenerated (eki-project#299)
- `ReplicateStream` and `InferReplicateStream` are removed; `DuplicateStreams` covers the same functionality (eki-project#299)
- Custom ops register themselves with the `@register_custom_op` decorator instead of being listed by hand in the `custom_op` packages (eki-project#299)
- The HLS/TCL code-generation templates moved from `finn.custom_op.fpgadataflow.templates` to `src/finn/templates/codegen/`, loaded with `finn.templates.load_codegen_template` (eki-project#299)
- Invalid inputs raise `FINNUserError` and broken invariants `FINNInternalError` instead of `AssertionError`/`Exception` everywhere in `src/` (eki-project#299, eki-project#300)
- `rtlsim_output_to_npy` and `unpack_innermost_dim_from_hex_string` take `packed_bits`/`target_bits` instead of `packedBits`/`targetBits`, and `finn.transformation.streamline.streamline_plus` no longer re-exports the transformations of the other streamlining modules (eki-project#300)

### Fixed
- Alveo links with Vivado 2023.1, 2023.2 and 2024.2 placed and routed the kernel clock at 100 MHz whatever `synth_clk_period_ns` asked for; the link now re-creates the kernel clock at the requested frequency (eki-project#301)
- The XDC of the Vitis kernels was silently dropped at link time (`Designutils 20-1275`) (eki-project#301)
- Kernels pinned to an SLR took the kernel reset of SLR0 across the SLR boundary, and only the Aurora transceiver was actually pinned: each kernel now takes the reset of its own SLR and every kernel with an SLR assignment (e.g. from `vitis_floorplan_file`) is pinned (eki-project#301)
- A second `[vivado]` line added to a v++ link configuration was glued onto the first (eki-project#301)
- The LUT estimate of the RTL MVAU was always 0 (eki-project#301)
- The pointer registers of `memstream` and the command registers of the AXI-Lite interface are replicated at synthesis (`MAX_FANOUT`) instead of fanning out over whole block RAM arrays (eki-project#301)
- Standalone thresholds (`standalone_thresholds`) rejected `MultiThreshold` nodes with a bipolar output (`out_scale=2`, `out_bias=-1`, e.g. the last layer of the cybsec MLP), which the fused MVAU conversion has accepted all along (eki-project#286)
- `finn build` and `finn auto` exit with code 1 when the build fails instead of always exiting with 0; the README describes the current `finn` commands (eki-project#306)
- `FINN_SETTINGS` pointing to a directory, and other user errors while loading the settings, print a short error message instead of a stack trace, unless `FINN_DEBUG=1` is set (eki-project#316)
- The settings wizard and the README no longer suggest that the settings have to live in `~/.finn/`, and FINN+ no longer creates `~/.finn/` when it only reads settings (eki-project#316)
- `finn --version` shows the `git describe` output instead of 0.0.0 in development installations (eki-project#316)
- `AUTOMATIC_DEPENDENCY_UPDATES` from the settings file or the environment was always overridden by the CLI; only `--skip-dep-update` overrides it now, and `finn check` no longer updates dependencies, as its help says (eki-project#316)
- `finn run` failed on every call with `run() got an unexpected keyword argument 'num_default_workers'` (eki-project#300, eki-project#316)
- Declare the missing `psutil` dependency, without which `finn build` failed on a plain `pip install finn-plus` (eki-project#288)
- (Xilinx) RTL data width converters for integer down-conversions use the small serializer again instead of the generic converter, which had cost up to 2.8x the LUTs since the upstream sync (Xilinx#1710, eki-project#292)
- RTL data width converters between stream widths that are not integer multiples of each other (e.g. 24 to 32 bit) stalled periodically and only reached about two thirds of their throughput; they now run at full rate for a slightly larger buffer (eki-project#290)
- The simulation-based FIFO sizing (`distributed_sim`) sporadically failed its final validation with a timeout for short simulations such as fully unrolled MLPs: the nodes other than the output node simulated a timing-dependent number of extra cycles after the stop, which set the cycle limit and inflated the measured FIFO occupancies; the simulation now stops deterministically (eki-project#295)
- The simulation-based FIFO sizing never finished for some double-pumped RTL MVAUs (`pumpedCompute`, e.g. with `SIMD == MW`): the C++ simulation released the reset just before a rising edge shared by `ap_clk` and `ap_clk2x`, so the pumped core came out of reset in the wrong phase; the reset is now released right after the edge, as in the Python simulation and in hardware (eki-project#297)
- `DuplicateStreams` and `StreamingSplit` reported too few expected output words for inputs whose first dimension is not 1 (e.g. `[seq, dim]` tensors or a batch), so their RTL simulation timed out for such shapes (eki-project#299)
- `MoveTransposePastJoinAdd`, `MoveTransposePastJoinMul` and `MoveTransposePastJoinConcat` also moved Transposes with different permutations past the join and kept only the first permutation, which changed the function of the graph; such joins are now left untouched (eki-project#300)
- `InferPixelPaddingDeconv` could leave out the Im2Col of a ConvTranspose with a 1x1 kernel and non-zero padding when an unpadded ConvTranspose had been converted before it (eki-project#300)
- The `ports_per_device` limit of the Aurora multi-FPGA partitioner had no effect, because the connections of a device were summed over the wrong nodes; partitionings that need more ports per device than configured are now rejected (eki-project#300)

## 1.6.1 - 01.10.2026

### Changed
- The `finn-plus-tests` package is removed: the test suite is no longer packaged, `finn test` runs it from the `tests/` directory of a repository checkout (`--tests-path`, default `./tests`) and its tooling is available as the `test` extra (`pip install finn-plus[test]`) (eki-project#284)

### Fixed
- A plain `pip install finn-plus` could not start the CLI because it imported `junitparser`, a dependency of the optional test suite, on start-up (eki-project#284)
- The cycle estimate of the RTL sliding window generator in 1D depthwise mode was about 2x too low for windows spanning a whole sequence, and `SetFolding` now folds the window generator together with the pooling/depthwise layer it feeds so that it no longer becomes the throughput bottleneck (eki-project#280)

## 1.6.0 - 28.09.2026

### Added
- **Sync with upstream `dev` branch, including FINN v1.0.0-alpha** (Xilinx#1687, up to Xilinx#1703): pulls in all upstream `dev` changes since April 2026, see the sections below for the user-facing ones (eki-project#259)
- **Empirical QoR estimation**: regression models fitted on the CI microbenchmark database predict post-synthesis LUTs and power per layer (eki-project#260)
    - *Corresponding poster @ FPT'25: ["Empirical QoR Estimation Flow for Fast Design Space Exploration of DNN Dataflow Accelerators"](https://doi.org/10.1109/ICFPT67023.2025.00044)*
    - See [QoR README](src/finn/qor/README.md); this is the initial implementation, extensions will follow soon
- `verify_nodewise_report` build option: the `folded_hls_cppsim` and `node_by_node_rtlsim` verification steps also execute the folded graph with the Python implementation of every layer and report the first node whose simulated output deviates (eki-project#263)
- Improved diagnostics in the PYNQ driver: multi-pass dataset validation (`passes` kwarg of `validate`) with per-sample predictions saved next to the report, and the driver's unit tests run on the board at the start of every CI measurement (eki-project#263)
- Build config option `large_fifo_mem_style` is back (`auto`/`block`/`distributed`/`ultra`): it pins the memory style of the FIFOs that `fifo.sv` would back with BRAM/URAM after sizing, since the RTL's `auto` takes URAM for every FIFO deeper than 2028 entries (eki-project#259)
- (Xilinx) New hardware operators: `PWPolyF` (piecewise-polynomial GELU/SiLU/Sigmoid/Tanh, RTL, Versal only) with a `PWPolyFunction` QONNX op and PyTorch export modules in `finn.util.torch_hw_modules` (Xilinx#1573), `HWWhere` (Xilinx#1579), `Pad1D` (1D padding / CLS token insertion) (Xilinx#1620), `SelectToken` and `Crop_rtl` (Xilinx#1639), `HWSoftmax_rtl` (Xilinx#1624)
    - New conversion transformations in the `convert_to_hw` package: `InferPWPolyFLayer`, `InferWhereLayer`, `InferPad1DLayer`, `InferSelectTokenLayer`
- (Xilinx) MLO: tiled RTL MVAU (`TH` attribute, Xilinx#1566, Xilinx#1594) and DDR weight streaming for `FINNLoop` (`mem_type`, `address_offset`, `AssignMemoryOffset`, new build step `step_assign_ddr_weight_offsets`, MLO weight export in the driver) (Xilinx#1607, Xilinx#1664)
- (Xilinx) `Requant_rtl` supports `mem_mode=internal_decoupled` with memstreamed scale and bias, also inside `FINNLoop` (Xilinx#1657)
- (Xilinx) URAM support and resource/efficiency estimation for `Thresholding_hls`, `Lookup` (new `ram_style` attribute), `ElementwiseBinary_hls` and the RTL sliding window generator (Xilinx#1586)
- (Xilinx) RTL elementwise operations now support int/float and int/int operand combinations (Xilinx#1570, Xilinx#1649)
- (Xilinx) `InnerShuffle` supports a fused reshape via the `transpose_in_shape` attribute (Xilinx#1649, Xilinx#1669)
- (Xilinx) New streamlining transformations `ExtractMultiThresholdScaleBias` (Xilinx#1567) and `MoveMulPastJoinMul` (Xilinx#1275); unsigned identity Quant nodes are converted to MultiThreshold (Xilinx#1653)
- (Xilinx) `AbsorbElementwiseOpsIntoRequant` absorbs scalar Mul/Add nodes into `Requant`; `InferRequantLayer` gained a `bitwidth_threshold` (build config `requant_bitwidth_threshold`, default 9) to prefer Requant over Thresholding for high-bitwidth activations (Xilinx#1569)
- (Xilinx) Build config: `inject_steps_before`/`inject_steps_after` to run custom steps around named steps (Xilinx#1591), `verify_rtlsim_behavioral` (behavioral models + FIFO gauge for rtlsim verification) and `debug_fifo` (per-FIFO transaction logs in `<output_dir>/debug/fifo_logs`) (Xilinx#1592)
- (Xilinx) rtlsim: watchdog timeouts are derived from the cycle estimate (`LIVENESS_THRESHOLD` only raises them), stitched-IP rtlsim of models with AXI-MM weight streaming loads the weight images automatically, `FINN_XELAB_MT` bounds the xelab thread count (Xilinx#1612, Xilinx#1614, Xilinx#1674)
- (Xilinx) `FINN_TOOL_DIR_OVERRIDE` redirects Xilinx tool invocations (`vivado`, `vitis_hls`, `vitis-run`, `xelab`) to a shim directory (Xilinx#1600)
- (Xilinx) `ApplyConfig` reports configurations for non-custom-op nodes instead of silently ignoring them (Xilinx#1593); `execute_onnx` validates input tensor names (Xilinx#1576)
- (Xilinx) Board support: `AUP-ZU3_8GB` (Xilinx#1659)

### Changed
- New build step `step_minimize_bit_width_initial` runs the bit width minimization once directly after the conversion to HW layers (default steps and benchmark DUT step lists), so that layer specialization and folding see minimized datatypes instead of the placeholders left by datatype inference (32 bit MAC results, 64 bit initializers from the ONNX passes frontend). Upstream's datatype-only first pass `step_minimize_bit_width_datatype_only` (Xilinx#1700) is available as well but not used by default: with the INT64 placeholder annotation of the onnx-passes frontend a datatype-only pass leaves the inflated widths in place (eki-project#259)
- `step_prepare_synthesis` is skipped when no bitfile is requested (in line with `step_synthesize_bitfile`) (eki-project#259)
- `InferRequantLayer` derives the output datatype of converted `Quant` nodes from the node attributes instead of the (possibly missing) tensor annotation (eki-project#259); it skips signed-output `MultiThreshold` nodes with `out_bias == 0` and points to `AbsorbScalarBiasIntoMultiThreshold` (Xilinx#1699)
- Improved stability and diagnostics of the test/regression CI infrastructure (eki-project#255, eki-project#259, eki-project#261, eki-project#267, eki-project#268, eki-project#272)
- (Xilinx) FIFO consolidation (Xilinx#1658, Xilinx#1679): all RTL FIFOs are built from a single `finn-rtllib/fifo/hdl/fifo.sv` (SRL / LUTRAM / BRAM / URAM selected by `ram_style`, new value `srl`); the Vivado `axis_data_fifo` implementation (`impl_style=vivado`), `SplitLargeFIFOs` and the `split_large_fifos` build config option are removed
- (Xilinx) Out-of-context synthesis now runs place & route inside the stitched-IP Vivado project (`CreateStitchedIP(run_synth, run_pnr)`); `step_out_of_context_synthesis` keeps its name and report (`ooc_synth_and_timing.json`) but reuses the stitched-IP project, the separate `vivadocompile` flow is gone. `CreateStitchedIP` takes `run_synth` instead of `vitis`. Power estimation opens the routed checkpoint. (Xilinx#1587)
- (Xilinx) `AbsorbSignBiasIntoMultiThreshold` is renamed to `AbsorbScalarBiasIntoMultiThreshold` (absorbs any scalar bias, bounded by `max_bitwidth_increase`); the old name remains as a deprecated alias (Xilinx#1173)
- (Xilinx) MVAU: the `dynamic_input` attribute is replaced by `mem_mode="dynamic"`, new memory mode `external_mem` for MLO weight streaming (Xilinx#1566)
- (Xilinx) `InsertFIFO` takes `ram_style` instead of `max_qsrl_depth`/`vivado_ram_style`; `LoopExtraction` takes the loop body template path (default: build directory) instead of writing into the working directory (Xilinx#1680)
- (Xilinx) `npy2apintstream`/`apintstream2npy` lost the element-bits template parameter and cnpy is vendored into `src/finn/templates/npy2stream` (no separate `cnpy` dependency anymore, cppsim compiles with C++17); `finnpy_to_packed_bytearray` lost the `fast_mode` argument and is much faster (Xilinx#1588, Xilinx#1625)
- (Xilinx) `finn.util.mlo_sim` moved to `finn.util.rtlsim`, `is_mlo` to `finn.util.fpgadataflow`; `finn-rtllib/mlo/fetch_weights*` moved to `finn-rtllib/fetch_weights/`; upstream `derive_characteristic` based FIFO sizing remains removed in FINN+ (eki-project#259)
- (Xilinx) finn-hlslib dependency bumped to `8d979e2b` (Xilinx#1588)
- (Xilinx) Node-by-node rtlsim verification is skipped for models mixing HLS floating-point ops with RTL LayerNorm (known xsim DSP conflict) (Xilinx#1564)
- (Xilinx) DWC consolidation (Xilinx#1660): the RTL DWC (`finn-rtllib/dwc/hdl/vpc.sv`) handles any input/output width ratio, so the integer-ratio restriction at specialization is gone
- (Xilinx) RTL sources are referenced from `finn-rtllib` in the stitched-IP project instead of being copied per node (Xilinx#1703)
- (Xilinx) RTL SWG index computations optimized for timing (Xilinx#1509); RTL elementwise broadcast memstreams compacted (Xilinx#1616)
- (Xilinx) `finn-rtllib/swg` is identical to upstream again: the depthwise-mode deadlock fix and counter width tightening of Xilinx#1698 supersede the FINN+ fix (eki-project#264)
- (Xilinx) RTL MVAU is selected for datatypes wider than 8 bit as well (Xilinx#1568), bounded by the DSP datapath widths of the target part (`get_dsp_datapath_limits`, Xilinx#1696)
- (Xilinx) Datatype minimization for more layers: `Lookup` minimizes its embedding datatype and `GlobalAccPool` its output datatype (Xilinx#1701); `Pool` minimizes its accumulator/output datatype (`AccPool`/`AvgPool`; `AccumBits` of `QuantAvgPool`) and passes the input datatype through for `MaxPool` when datatypes change after conversion (Xilinx#1697, Xilinx#1701, eki-project#259)

### Fixed
- ImageNet validation in the Pynq driver could count a first image in place of a last one at the end of a pass, making the reported top-1 accuracy vary by single images between runs of the same bitfile (eki-project#263)
- Runtime-writable weights were never written on the CI board because the driver looked for `runtime_weights/` relative to the working directory and skipped the load silently when it was missing; the weight directory is now resolved next to `settings.json` and a missing directory is an error for accelerators with runtime-writable weights (eki-project#255)
- The MLO (DDR) weight directory of the Pynq driver was resolved relative to the working directory as well; it is now taken from next to `settings.json` like `runtime_weights/`, and a missing directory reports what to pass instead of failing on the first `.dat` file (eki-project#259)
- The distributed (FIFO-sizing) simulation rebuilt each isolated node from every declared attribute type, materializing defaults such as `address_offset=0`; since the FINNLoop/MVAU DDR base-address logic is gated on the presence of that attribute, the loop IP generation inside the sizing build failed for every non-tiled MLO design. Only the attributes a node carries are copied now, and a failed loop IP generation quotes Vivado's errors (eki-project#271, eki-project#259)
- The per-node projects of the FIFO-sizing simulation synthesize with two Vivado jobs instead of one per FINN worker, which got parallel node builds OOM-killed (`CreateStitchedIP(synth_jobs=...)`); `Reshape_rtl` referenced the DWC source that upstream renamed to `vpc.sv` (eki-project#259)
- The RTL sliding window generator deadlocked on the last element of a feature map when its input arrived no faster than its window rate (eki-project#264, superseded by Xilinx#1698)
- The Pynq driver failed to unpack FLOAT outputs on the board (`packed_bytearray_to_finnpy_float` with reversed endianness) (eki-project#265)
- The CIFAR-100 validation in the Pynq driver fed raw pixel values into the float input of the ResNet-18 accelerator; the CIFAR validator now normalizes the inputs (`normalize`, `norm_mean`, `norm_std` kwargs of `validate`) (eki-project#255)
- The generated top functions of `StreamingSplit_hls`, `StreamingConcat_hls` and `ScaledDotProductAttention_hls` were not pipelined: Split and Concat moved one token per 5 cycles, which made them the throughput bottleneck of the RadioML and vision transformers, and the attention head processed frames strictly one after the other, adding its fill/drain latency to every frame interval; all three are now dataflow regions, Split/Concat run at one token per cycle and consecutive frames overlap inside the attention head (eki-project#274, eki-project#275)
- (Xilinx) `OuterShuffle` cycle estimation works without Vivado (Xilinx#1688)
- (Xilinx) HLS `Requant` achieves II=1 again on Vitis HLS 2024.2 (Xilinx#1563)
- (Xilinx) `MoveAddPastMul` left a stale integer datatype annotation on the folded bias (Xilinx#1571)
- (Xilinx) `Thresholding_rtl` rejects unsorted thresholds at code generation (Xilinx#1583) and lays out the runtime-writable threshold file like the RTL address space, which mismatched for `numSteps < 2^outputBits` (Xilinx#1685)
- (Xilinx) MLO: stream width mismatch in the intermediate frame buffer when the first and last loop-body layers have different PE (Xilinx#1584), tiled MVAU fails at code generation instead of stalling in hardware when `TH` does not divide the tile (Xilinx#1606), FINNLoop adjacency guard for thresholding layers (Xilinx#1622), parameter stream numbering with decoupled `Requant_rtl` (Xilinx#1666)
- (Xilinx) `ElementwiseBinary_hls` cppsim over-read a broadcast operand on the last axis (Xilinx#1610)
- (Xilinx) Quant to MultiThreshold conversion accumulates thresholds in float64, so they no longer differ from the Quant node by one step at level boundaries (Xilinx#1635)
- (Xilinx) rtlsim: the performance report separates end-to-end latency from steady-state throughput (Xilinx#1632), NaN/Inf values in rtlsim inputs or outputs raise a clear error (Xilinx#1564)

### Removed
- Not pulled from upstream: the SLASH/V80 linker (`alveo_build.py`), phase-based build steps, `build_dataflow_checks` (including the folding-config/target-fps and verification-prerequisite checks of Xilinx#1665/Xilinx#1673), the Jenkins CI package (eki-project#259)
- The outdated `tutorials/fpga_flow` tutorial (still documented the Docker-based flow) (eki-project#259)

## 1.5.0 - 05.09.2026

### Added
- **New distributed simulation infrastructure** for search-based FIFO sizing and performance simulation (eki-project#187)
    - *To be presented as a poster @ FPL'26 and full paper @ H2RC (SC'26)*
- **Multi-FPGA inference support** (eki-project#23)
    - *Corresponding paper @ HEART'25: ["AuroraFlow, an Easy-to-Use, Low-Latency FPGA Communication Solution Demonstrated on Multi-FPGA Neural Network Inference"](https://doi.org/10.1145/3728179.3728190)*
    - Initial communication backend: [AuroraFlow](https://github.com/pc2/AuroraFlow) (new dependency)
    - See [MultiFPGA README](src/finn/transformation/fpgadataflow/multifpga/README.md) for usage and development information
- **Live-FIFO sizing improvements**: parallelized SDP creation, improved resilience against latency jitter (eki-project#237)
    - *Corresponding paper @ ARC'26: ["LiveFIFO: FPGA-in-the-Loop Buffer Sizing for Dataflow Accelerators"](https://doi.org/10.1007/978-3-032-29365-7_3)*
- **Experimental Multi-DNN support**: run several DNNs on one accelerator (eki-project#213)
    - Three modes, selected via the `Generation.mode` key of the multi-DNN config JSON (`multi_dnn_config_path`):
        - `Parallel`: the models run side by side, with their inputs/outputs optionally combined channelwise
        - `SelectableWeights`: the models share one datapath and are switched by swapping weights at runtime
        - `PartialReconfiguration`: the models are swapped at runtime via DFX, using a partial bitstream per model
    - New build steps: `step_apply_multi_dnn`, `step_collapse_multi_dnn` and `step_prepare_nodecontainer`
    - New custom ops: `DNNContainer` and `NodeContainer`
    - New RTL components for the DFX flow under `finn-rtllib/dfx/` (wrapper, scheduler, tUSER passthrough, decoupling) plus a `selector` and an ICAPE3 wrapper
    - Automatic DFX floorplanning (`dfx_auto_floorplanning.tcl`); PR region resource reports and an SVG floorplan diagram are written to the report directory
    - Partial bitstreams are copied into `<output_dir>/bitfile/partial_bitstreams`
    - The Pynq driver can drive multi-DNN accelerators, including DFX reconfiguration and tUSER-based round-robin scheduling
- Support for Python 3.14 (eki-project#233)
- Added ResNet-18 model support and build flows (eki-project#182)
- Added dataset validation to the Pynq driver and CI validation workflow (eki-project#173)
- Error lines from Vivado logs are printed to console in case of failing synthesis runs (eki-project#190)
- Added `CHANGELOG.md` and `CITATION.cff` files
- (Xilinx) **Multi-Layer Offload (MLO / FINNLoop)**: looping execution across layers (loop rolling, stream tapping with skid buffer, weight fetching, and intermediate frame buffering on HBM/DRAM) (Xilinx#1489, Xilinx#1415, Xilinx#1466, Xilinx#1559)
- (Xilinx) RTL and HLS integer Requantization operators (`Requant_rtl`, `Requant_hls`) with baked-in weights (Xilinx#1557)
- (Xilinx) Float2Int custom operator and conversion transformation (`InferQuantAsFloat2Int`) (Xilinx#1512, Xilinx#1523)
- (Xilinx) Support for FLOAT32 RTL elementwise operations (`ElementwiseBinary_rtl`) (Xilinx#1530, Xilinx#1545)
- (Xilinx) Node-by-node waveform saving during RTL simulation (Xilinx#1547)

### Changed
- Modular creation of linker files (New class: `VitisLinkConfig`) (formerly eki-project#27, now eki-project#23)
    - Linker config files are now changed using `Transformation`s as well
    - Linker config and runner scripts are now provided as Jinja2 templates
- New step: `step_prepare_synthesis` (eki-project#23)
    - (Vitis Alveo) Adds IODMAs, creates StreamingDataflowPartitions, stitches IPs, generates XOs.
    - (Zynq) Nothing changed.
    - New build path: `... -> step_prepare_synthesis -> step_synthesize_bitfile -> ...`
- Vivado Stitch Projects have names specifying the nodes they contain if there are 3 or fewer nodes in the project (eki-project#190, eki-project#222)
- The dependency definition file can now be found at `src/finn/interface/external_dependencies.yaml` instead of the repository root (eki-project#23, eki-project#216)
- Split the monolithic `convert_to_hw_layers.py` into a `convert_to_hw` package with one file per operator for better maintainability (eki-project#220)
- Dependencies can now be cached even without commit hash or Last-Modified header (eki-project#242)
- CI caches dependencies using the dependency definition file as key (eki-project#242)
- The Pynq driver is now a standalone package: `finn-plus-driver` (eki-project#234)
- `onnx-passes` is now a Python package dependency instead of a FINN+ external dependency (eki-project#233)
- If the `target_fps` cannot be met during folding, FINN+ prints a warning with details (eki-project#209)
- Added warnings for floating point operations in the graph (eki-project#123, eki-project#227)
- Failed tests in the CI are now immediately printed (eki-project#229)
- Set the default start method for multiprocessing from `fork` to `spawn` (eki-project#229)
- Tests receive deterministic per-item seeds for RNG (eki-project#230)
- Zynq builds now generate the accelerator clock with a PLL (Clocking Wizard) instead of the processing system, for exact and static clock generation
- The instrumentation core now supports `tLast` generation and simple `tUSER`-based scheduling, and computes the running average in software to reduce pipeline depth (eki-project#212)
- (Xilinx) LayerNorm parallelism scaling below N/SIMD = 12 (Xilinx#1534)
- (Xilinx) Generic `step_convert_to_hw` transformation application in default build flow (Xilinx#1542)
- (Xilinx) Optional skipping of the very first transpose node (NCHW -> NHWC) in build flow (Xilinx#1535)
- (Xilinx) Accurate expected cycle estimation for Shuffle operations accounting for subsequent decompositions (Xilinx#1537)
- (Xilinx) Optimized RAM style attributes for baked-in weights thresholding (Xilinx#1515)
- (Xilinx) Support for `DuplicateStreams` across additional graph patterns (Xilinx#1529, Xilinx#1532)

#### Removed
- Removed old "largefifo_rtlsim" and "characterize" FIFO sizing methods, superseded by the new distributed simulation based sizing (eki-project#187)
- Removed deprecated ops (`AddStreams`, `ChannelwiseLinear`, `StreamingEltwise`) (eki-project#162, eki-project#225)
- Removed Jupyter notebooks and subpackage in favor of an updated Wiki (eki-project#241)
- Removed end2end tests from the Pytest test suite in favor of full regression testing builds in our CI (eki-project#223)

#### Fixes
- Git timeouts now display a timeout message instead of "Internal Exception" (eki-project#243)
- Fixed incorrect clock frequency reporting in the Pynq driver
- Fixed warnings raised during streamlining and added more descriptive details to reorder and absorb warnings (eki-project#207)
- Fixed that `wget` timeouts would crash FINN+, even if dependencies were only checked, not updated (eki-project#23, eki-project#208)
- Fixed cases in which folding would accidentally create streams wider than `mvau_wwidth_max` due to a missing PE check (eki-project#209)
- `MVAU_hls` now correctly checks that `AP_INT_MAX_W` is below 8192 (eki-project#209)
- Fixed `LD_LIBRARY_PATH` not being set correctly for PyBind-based simulation (eki-project#224)
- Fixed segmentation faults in Vivado simulation infrastructure (eki-project#228)
- Fixed C++ driver deployment package generation, Vitis synthesis log handling, and post-synthesis report collection (eki-project#249)
- (Xilinx) Fixed threshold datatype minimization for HLS MVAU/VVAU and narrowing cast handling when WT < WI (Xilinx#1561, Xilinx#1553)
- (Xilinx) Fixed integer processing in `minimize_accumulator_width` (Xilinx#1524)

## 1.4.0 - 03.03.2026
### Added
- Reworked user interface, settings and dependency management (eki-project#118)
    - Various new CLI commands. Documentation can be found in PR eki-project#118 or the Wiki or by typing `finn --help`
    - Added new method to fetch custom dependencies (`external_dependencies.yaml`)
    - Added wizards to help setup FINN+s' settings and build flows
    - Added option to specify a model in the build flow config itself
    - `XILINX_LOCAL_USER_DATA=no` will now be set automatically, unless specified otherwise
- Updated Pynq driver (eki-project#100)
- Experimental addition of [ONNX Passes](https://github.com/iksnagreb/onnx-passes) (eki-project#116)
- Enable node rtlsim for Attention CustomOp (eki-project#167)
- (Xilinx) FP16 and fixed-point support for thresholding and elementwise ops (Xilinx#1422, Xilinx#1444, Xilinx#1445)
- (Xilinx) Support for multiple weight sets for the memstreamer component (Xilinx#1441, Xilinx#1443)
- (Xilinx) Support for QONNX' new operator versioning scheme, specifically Trunc v2 (Xilinx#1468, Xilinx#1480)
- (Xilinx) New HLS Softmax operator (Xilinx#1439)
- (Xilinx) New HLS Crop operator (Xilinx#1501)
- (Xilinx) New RTL + HLS LayerNorm operators (Xilinx#1498, Xilinx#1506)
- (Xilinx) Support for Relu activation as elementwise operator (Xilinx#1479)


### Changed
- Build flow configs are not allowed to contain unknown keys anymore (eki-project#118)
- By default _all_ `DataflowOutputType` will be produced now (eki-project#118)
- Updated QONNX to version `1.0.0` and moved into project dependencies
- Moved Brevitas to project dependencies
- Improved dependency management (FINN+ should start quicker now)
- Improved Live-FIFO sizing (eki-project#158)
- Rework of Transformer example models and their build flows (eki-project#129, eki-project#160)
- Supporting different input and output shapes for DataWidthConverters (eki-project#163)
- `AddStreams`, `Channelwise_Op`, `DuplicateStream` and `StreamingEltwise` are _marked_ as deprecated. They will be deprectated in 1.5.0 (eki-project#166)
- (Xilinx) Generalized transpose and reshape support (Xilinx#1419)


### Deprecated
- Mostly deprecated use of environment variables in eki-project#118

### Removed
- Removed unused parts of `build_dataflow.py`

### Fixes
- Fix possibility to neither specify a folding config nor a target FPS (eki-project#118)
- Fixed wrong behaviour when specifying `output_dir: ~` in the build flow config
- Fixed that just-installed packages were not immediately available
- Fixed wrong transformation application which could cause large runtimes and unexpected ordering of the model graph (eki-project#147)
- Fixed `minimize_accumulator_width` failures that appeared due to floating point rounding errors (eki-project#153)
