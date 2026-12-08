"""Write dense and sparse build configurations for the bundled example networks.

Each network is built twice with the same throughput target and standalone thresholds, once
with the dense FINN+ flow and once with enable_sparse_mvau. The build definitions come from
src/finn/benchmarking/dut/*.yml; their fixed folding and specialization files are dropped so
that the folding is derived from target_fps in both builds.

usage: make_configs.py <finn-plus checkout> <output dir> <level>
  level "estimate": stop after the estimate reports
  level "synth":    stitched IP, RTL simulation and out-of-context synthesis
"""
import sys
from pathlib import Path

import yaml

repo, out, level = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
DEFAULT_STEPS = [
    "step_qonnx_to_finn", "step_tidy_up", "step_streamline", "step_convert_to_hw",
    "step_minimize_bit_width_initial", "step_create_dataflow_partition", "step_specialize_layers",
    "step_target_fps_parallelization", "step_apply_folding_config", "step_minimize_bit_width",
    "step_transpose_decomposition", "step_generate_estimate_reports", "step_assign_ddr_weight_offsets",
    "step_generate_hardware", "step_create_stitched_ip", "step_measure_rtlsim_performance",
    "step_out_of_context_synthesis", "step_prepare_synthesis", "step_synthesize_bitfile",
    "step_make_driver", "step_deployment_package",
]
# network: (dut yml, model, target_fps, extra options)
NETWORKS = {
    "cybsec-mlp-w2a2": ("cybsec", None, 1_000_000, {}),
    "tfc-w2a2": ("bnn-pynq", "models/bnn-pynq/tfc-w2a2_qonnx.onnx", 100_000, {}),
    "cnv-w2a2": ("bnn-pynq", "models/bnn-pynq/cnv-w2a2_qonnx.onnx", 1_000, {}),
    "kws-mlp-w3a3": ("kws", None, 200_000, {}),
    "vgg10-w4a4": ("vgg10", None, 50_000, {}),
    "resnet18-w3a3": ("resnet18", None, 500, {}),
    "mobilenetv1-w4a4": ("mobilenetv1", None, 500, {}),
}
LARGE = {"cnv-w2a2", "vgg10-w4a4", "resnet18-w3a3", "mobilenetv1-w4a4"}
only = sys.argv[4].split(",") if len(sys.argv) > 4 else list(NETWORKS)
out.mkdir(parents=True, exist_ok=True)
for name in only:
    dut, model, fps, extra = NETWORKS[name]
    cfg = yaml.safe_load((repo / "src/finn/benchmarking/dut" / f"{dut}.yml").read_text())
    model = model or cfg.pop("model_path")
    cfg.pop("model_path", None)
    for key in ("folding_config_file", "specialize_layers_config_file", "auto_fifo_strategy", "board", "shell_flow_type"):
        cfg.pop(key, None)
    steps = cfg.get("steps") or list(DEFAULT_STEPS)
    if "step_target_fps_parallelization" not in steps:
        steps.insert(steps.index("step_apply_folding_config"), "step_target_fps_parallelization")
    cfg.update(
        steps=steps,
        target_fps=fps,
        standalone_thresholds=True,
        fpga_part="xczu7ev-ffvc1156-2-e",
        synth_clk_period_ns=5.0,
        save_intermediate_models=True,
        **extra,
    )
    if level == "estimate":
        cfg["stop_step"] = "step_generate_estimate_reports"
        cfg["generate_outputs"] = ["estimate_reports"]
    else:
        cfg["stop_step"] = "step_out_of_context_synthesis"
        if "step_out_of_context_synthesis" not in steps:
            steps.insert(steps.index("step_create_stitched_ip") + 1, "step_out_of_context_synthesis")
        cfg["generate_outputs"] = ["estimate_reports", "stitched_ip", "out_of_context_synth"]
        if name in LARGE:
            # one frame through the stitched IP only: no node-by-node and no performance rtlsim
            cfg["verify_steps"] = ["initial_python", "stitched_ip_rtlsim"]
        else:
            cfg["generate_outputs"].insert(2, "rtlsim_performance")
            cfg["verify_steps"] = ["initial_python", "streamlined_python", "node_by_node_rtlsim", "stitched_ip_rtlsim"]
            cfg["verify_nodewise_report"] = True
    for variant, sparse in (("dense", False), ("sparse", True)):
        d = out / name / variant
        d.mkdir(parents=True, exist_ok=True)
        run_cfg = dict(cfg, enable_sparse_mvau=sparse, output_dir="output")
        (d / "build.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
        (d / "model_path.txt").write_text(str(repo / model))
    print(f"{name}: {len(steps)} steps, target_fps={fps}, model={model}")
