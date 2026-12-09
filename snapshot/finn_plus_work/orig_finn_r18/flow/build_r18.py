# Build the CIFAR-100 W3A3 ResNet-18 with the ORIGINAL FINN compiler (upstream Xilinx/finn 5c6d9b50)
# for Alveo U55C at 500 FPS, 5 ns clock, matching paper_builds/r18_dense/build.yaml of the FINN+ build.
# usage (inside the FINN docker): python build_r18.py <output_dir> [stop_step]
import os
import sys
import time
from datetime import datetime

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_steps import (  # noqa: E402
    step_r18_convert_to_hw,
    step_r18_streamline,
    step_r18_tidy,
    step_r18_trunc_v2_to_quantavgpool,
)

MODEL = "/mnt/data6/finn_plus_work/orig_finn_r18/model/resnet18_w3a3_cifar100.onnx"

steps = [
    "step_qonnx_to_finn",
    step_r18_trunc_v2_to_quantavgpool,
    "step_tidy_up",
    step_r18_tidy,
    step_r18_streamline,
    step_r18_convert_to_hw,
    "step_create_dataflow_partition",
    "step_specialize_layers",
    "step_target_fps_parallelization",
    "step_apply_folding_config",
    "step_minimize_bit_width",
    "step_generate_estimate_reports",
    "step_hw_codegen",
    "step_hw_ipgen",
    "step_set_fifo_depths",
    "step_create_stitched_ip",
    # OOC before rtlsim performance, so a problem in the optional performance
    # simulation cannot keep the build from reaching OOC synthesis
    "step_out_of_context_synthesis",
    "step_measure_rtlsim_performance",
]


def main():
    out_dir = sys.argv[1]
    stop_step = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "none" else None
    start_step = sys.argv[3] if len(sys.argv) > 3 else None
    cfg = build_cfg.DataflowBuildConfig(
        steps=steps,
        output_dir=out_dir,
        target_fps=500,
        synth_clk_period_ns=5.0,
        fpga_part="xcu55c-fsvh2892-2L-e",
        standalone_thresholds=True,
        save_intermediate_models=True,
        # FIFO sizing exactly as upstream ships it (these are the defaults, spelled out)
        auto_fifo_depths=True,
        auto_fifo_strategy=build_cfg.AutoFIFOSizingMethod.LARGEFIFO_RTLSIM,
        fifosim_input_throttle=True,
        # attempt 1 used the default split_large_fifos=False and failed in step_create_stitched_ip:
        # FIFO sizing gave StreamingFIFO_rtl_7 depth 36045 -> impl_style=vivado rounds it up to
        # 65536 > 32768, the maximum of Vivado's axis_data_fifo. split_large_fifos is upstream's
        # own option for exactly this (also used by the finn-examples / DAC2026 ResNet-50 builds).
        split_large_fifos=True,
        stop_step=stop_step,
        start_step=start_step,
        enable_build_pdb_debug=False,
        verbose=False,
        generate_outputs=[
            build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
            build_cfg.DataflowOutputType.STITCHED_IP,
            build_cfg.DataflowOutputType.OOC_SYNTH,
            build_cfg.DataflowOutputType.RTLSIM_PERFORMANCE,
        ],
    )
    t0 = time.time()
    print("start", datetime.now().isoformat(timespec="seconds"), "FINN_BUILD_DIR",
          os.environ.get("FINN_BUILD_DIR"), "NUM_DEFAULT_WORKERS",
          os.environ.get("NUM_DEFAULT_WORKERS"), flush=True)
    rc = build.build_dataflow_cfg(MODEL, cfg)
    print("end", datetime.now().isoformat(timespec="seconds"), "rc", rc,
          "elapsed_s", round(time.time() - t0, 1), flush=True)
    sys.exit(0 if rc == 0 else 1)


if __name__ == "__main__":
    main()
