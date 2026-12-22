"""Find scenarios for the three tests whose choice depended on block RAM for shallow memories."""
import shutil, sys
from pathlib import Path
import numpy as np
from qonnx.custom_op.registry import getCustomOp
from finn.transformation.fpgadataflow.specialize_layers import SpecializeDAMVAU, SpecializeSparseMVAU, lut_equivalents
import tests.fpgadataflow.test_specialize_da_unroll as a
import tests.fpgadataflow.test_specialize_sparse_mvau as b

print("few nonzero weights")
for impl in ("hls", "rtl"):
    for d in (0.03, 0.02, 0.015, 0.01):
        w = a.sparse_weights(density=d)
        m = a.make_layer(w, impl)
        f = getCustomOp(m.graph.node[0]).node_res_estimation(a.PART)
        u = m.transform(SpecializeDAMVAU(unroll_fpgapart=a.PART, clk_ns=5.0))
        n = u.graph.node[0]
        print(impl, d, round(lut_equivalents(f)), a.is_da(n), round(lut_equivalents(getCustomOp(n).node_res_estimation(a.PART))))

print("kept dense")
for d in (0.3, 0.35, 0.4, 0.45, 0.5):
    rng = np.random.default_rng(0)
    w = (rng.choice([-1, 1], size=(b.MW, b.MH)) * (rng.random((b.MW, b.MH)) < d)).astype(np.float32)
    m = b.make_layer(w, wdt="INT2")
    dense = lut_equivalents(getCustomOp(m.graph.node[0]).node_res_estimation(b.PART))
    i = getCustomOp(m.transform(SpecializeSparseMVAU(target_cycles_per_frame=b.DENSE_STEPS)).graph.node[0])
    k, mod = SpecializeSparseMVAU(target_cycles_per_frame=b.DENSE_STEPS, fpgapart=b.PART).apply(m)
    print(d, "dense", dense, "fewest", i.get_nodeattr("PE"), i.get_nodeattr("SIMD"), lut_equivalents(i.node_res_estimation(b.PART)), "switched", mod, b.cheapest_by_resources(w, b.DENSE_STEPS, wdt="INT2"))

import tests.fpgadataflow.test_fuse_unrolled_layers as c
import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
import json
print("fused graph")
for fps in (10_000_000, 12_000_000, 15_000_000, 20_000_000, 30_000_000, 50_000_000, 80_000_000):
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
