# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""TFC (as in tests/fpgadataflow/test_fifosizing.py) sized by distributed simulation, once per
variant: the default search, and a throttled initial simulation without the search. The
build itself runs through the finn CLI (run_tfc.sh), as the paper builds do.

usage: tfc_compare.py prepare OUTDIR VARIANT     export the model, write build.yaml
       tfc_compare.py summarize OUTDIR VARIANT   write OUTDIR/summary.json
VARIANT = search | throttled_peak
"""
import json
import re
import shutil
import sys
from pathlib import Path

mode, out, variant = sys.argv[1], Path(sys.argv[2]), sys.argv[3]

STEPS = [
    "step_qonnx_to_finn",
    "step_tidy_up",
    "step_streamline",
    "step_convert_to_hw",
    "step_create_dataflow_partition",
    "step_specialize_layers",
    "step_target_fps_parallelization",
    "step_apply_folding_config",
    "step_minimize_bit_width",
    "step_generate_estimate_reports",
    "step_generate_hardware",
    "step_measure_rtlsim_performance",
]

if mode == "prepare":
    import torch
    import yaml
    from brevitas.export import export_qonnx

    sys.path.insert(0, "/mnt/data6/finn_plus_work/worktrees/fifosim-throttle/tests")
    from testing_util.test import get_trained_network_and_ishape

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    model, ishape = get_trained_network_and_ishape("tfc", 2, 2)
    export_qonnx(model, torch.randn(ishape), out / "model.onnx")
    cfg = dict(
        steps=STEPS,
        auto_fifo_depths=True,
        target_fps=10000,
        synth_clk_period_ns=10.0,
        board="Pynq-Z1",
        fifosim_input_throttle=variant == "throttled_peak",
        fifosim_minimize=variant == "search",
        generate_outputs=["estimate_reports", "rtlsim_performance"],
        output_dir="output",
    )
    (out / "build.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    sys.exit(0)

log = (out / "output" / "build_dataflow.log").read_text(errors="replace")
stamps = {}
for key, pat in [("hardware", r"Running step: step_generate_hardware"), ("sizing_start", r"starting FIFO sizing"),
                 ("initial_sim", r"Running initial node-connected"), ("minimizing", r"Minimizing layers"),
                 ("validation", r"Running final end-to-end validation"), ("validated", r"Final validation simulation passed"),
                 ("rtlsim_perf", r"Running step: step_measure_rtlsim_performance")]:
    m = re.search(r"^\[([\d-]+ [\d:]+),\d+\]INFO:.*" + pat, log, re.M)
    stamps[key] = m.group(1) if m else None
throttle = re.search(r"one frame per (\d+) cycles", log)
report = out / "output" / "report"


def load(name):
    p = report / name
    return json.loads(p.read_text()) if p.exists() else None


fifo = load("fifo_sizing.json")
summary = dict(variant=variant, result=(out / "result.txt").read_text().split() if (out / "result.txt").exists() else None,
               throttle_interval=int(throttle.group(1)) if throttle else None, stamps=stamps,
               estimate=load("estimate_network_performance.json"), rtlsim=load("rtlsim_performance.json"),
               fifo_depths=fifo and fifo["fifo_depths"], total_fifo_size_kiB=fifo and fifo["total_fifo_size_kiB"],
               total_fifo_size_effective_kiB=fifo and fifo["total_fifo_size_effective_kiB"])
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
