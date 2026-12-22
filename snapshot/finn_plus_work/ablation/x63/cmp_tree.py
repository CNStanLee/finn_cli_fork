# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X63: does the search that compares the costs of the index windows choose other foldings for the ResNet-18 and LeNet-5 builds than the code they were built with?
usage: cmp_tree.py <build dir> ...  runs step_target_fps_parallelization of the tree on PYTHONPATH on the model of step_specialize_layers and compares with the model that the build saved"""
import logging, os, shutil, sys
from pathlib import Path
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from finn.util.settings import initialize_dummy_settings; initialize_dummy_settings()
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.builder.build_dataflow_steps import step_target_fps_parallelization
logging.disable(logging.WARNING)
KEYS = ("PE", "SIMD", "weight_format", "sfcsr_beats", "sfcsr_window", "sfcsr_reorder", "ram_style", "mem_mode", "resType")
def look(m):
    r = []
    for n in m.graph.node:
        if "MVAU" not in n.op_type and "Fused" not in n.op_type: continue
        i = getCustomOp(n); d = {"op": n.op_type, "out": n.output[0]}
        for k in KEYS:
            try: d[k] = i.get_nodeattr(k)
            except Exception: pass
        d["sfcsr_reorder"] = [int(x) for x in d.get("sfcsr_reorder", [])]; r.append(d)
    return r
for b in sys.argv[1:]:
    y = [p for p in ("build_front.yaml", "build.yaml") if os.path.exists(f"{b}/{p}")][0]; tmp = "/mnt/data6/finn_plus_work/scratch/x63/cmp_tree_out"; shutil.rmtree("/mnt/data6/finn_plus_work/scratch/x63/cmp_tree_out", ignore_errors=True)
    cfg = DataflowBuildConfig.from_yaml(open(f"{b}/{y}").read()); cfg.output_dir = Path(tmp); os.makedirs(tmp + "/report", exist_ok=True)
    m = step_target_fps_parallelization(ModelWrapper(f"{b}/output/intermediate_models/step_specialize_layers.onnx"), cfg); new, old = look(m), look(ModelWrapper(f"{b}/output/intermediate_models/step_target_fps_parallelization.onnx"))
    diff = [(o, n) for o, n in zip(old, new) if {k: v for k, v in o.items() if k != "out"} != {k: v for k, v in n.items() if k != "out"}]
    print(f"{os.path.basename(b.rstrip('/'))}: {len(old)} and {len(new)} matrix units, {len(diff)} differ", flush=True)
    for o, n in diff: print("   ", {k: (o.get(k), n.get(k)) for k in KEYS + ("op",) if o.get(k) != n.get(k)}, flush=True)
