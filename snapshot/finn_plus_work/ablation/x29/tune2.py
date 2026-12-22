"""Find scenarios for the three tests whose choice depended on block RAM for shallow memories."""
import shutil, sys
from pathlib import Path
import numpy as np
from qonnx.custom_op.registry import getCustomOp
from finn.transformation.fpgadataflow.specialize_layers import SpecializeDAMVAU, SpecializeSparseMVAU, lut_equivalents
import tests.fpgadataflow.test_specialize_da_unroll as a
import tests.fpgadataflow.test_specialize_sparse_mvau as b

import tests.fpgadataflow.test_fuse_unrolled_layers as c
import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
import json
print("fused graph")
for fps in (7_000_000, 12_000_000, 25_000_000, 30_000_000, 40_000_000, 60_000_000):
    r = []
    for by in (False, True):
        d = Path(sys.argv[1]) / f"{fps}_{by}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        cfg = build_cfg.DataflowBuildConfig(output_dir=str(d / "output"), synth_clk_period_ns=5.0, fpga_part=c.PART, standalone_thresholds=True, target_fps=fps, mvau_wwidth_max=10000,
                                            steps=build_cfg.estimate_only_dataflow_steps, generate_outputs=[build_cfg.DataflowOutputType.ESTIMATE_REPORTS], save_intermediate_models=True,
                                            enable_da_mvau=True, da_mvau_unroll=True, enable_sparse_mvau=True, fuse_unrolled_layers=True, da_mvau_unroll_fused=by)
        rc = build.build_dataflow_cfg(str(c.export_mlp(d)), cfg)
        t = json.loads((d / "output/report/estimate_layer_resources.json").read_text())["total"]
        r.append((c.op_types(c.ModelWrapper(str(d / "output/intermediate_models/step_generate_estimate_reports.onnx"))), round(lut_equivalents(t))))
    print("FPS", fps, r, flush=True)
