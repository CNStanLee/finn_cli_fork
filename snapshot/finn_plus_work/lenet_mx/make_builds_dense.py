# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense baseline (2026-12-21): as make_builds.py with the sparse and adder-graph options of the flow off.
Build folders for the mixed LeNet-5 (2026-12-21): one per target FPS, all on the ZCU104 at 5 ns, with the
selection between dense, N:M and unrolled (adder graph) layers of the flow switched on as for the small designs.
usage: make_builds.py EXPORTDIR PREFIX STOP_STEP FPS..."""
import sys
from pathlib import Path

import yaml

exp, prefix, stop = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
steps = ["step_tidy_up", "step_convert_to_hw", "step_minimize_bit_width_initial", "step_create_dataflow_partition",
         "step_specialize_layers", "step_target_fps_parallelization", "step_apply_folding_config",
         "step_minimize_bit_width", "step_transpose_decomposition", "step_generate_estimate_reports",
         "step_generate_hardware", "step_create_stitched_ip", "step_measure_rtlsim_performance",
         "step_out_of_context_synthesis"]
for fps in sys.argv[4:]:
    d = Path(f"{prefix}{fps}")
    d.mkdir(parents=True, exist_ok=True)
    # wide weight words: the HGQ convolutions have 8 to 10 bit weights; no relaxation of the target, so that a layer
    # that cannot reach it folded is judged against its adder graph at the target itself
    c = dict(target_fps=int(float(fps)), mvau_wwidth_max=int(__import__("os").environ.get("WWMAX", "1024")),
             folding_two_pass_relaxation=False, steps=steps, standalone_thresholds=True,
             requant_bitwidth_threshold=16, fpga_part="xczu7ev-ffvc1156-2-e", synth_clk_period_ns=5.0,
             save_intermediate_models=True, stop_step=stop,
             generate_outputs=["estimate_reports", "stitched_ip", "rtlsim_performance", "out_of_context_synth"],
             output_dir="output", enable_sparse_mvau=False, enable_da_mvau=False,
             verify_steps=["stitched_ip_rtlsim"],
             verify_input_npy=str(exp / "input.npy"), verify_expected_output_npy=str(exp / "expected_output.npy"))
    yaml.safe_dump(c, open(d / "build.yaml", "w"), sort_keys=False)
    (d / "model_path.txt").write_text(str(exp / "model.onnx") + "\n")
    print(d)
