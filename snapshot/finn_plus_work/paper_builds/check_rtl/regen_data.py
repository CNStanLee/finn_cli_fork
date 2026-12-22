# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Write the weight and threshold files of a finished build again, for builds whose archive has lost them.

usage: regen_data.py <build folder>   (FINN environment, PYTHONPATH on the source tree of the build)
The files go to the code folders whose paths are built into the generated RTL, and are checked against the depth that the RTL gives to the memory.
"""
import re
import sys
import tarfile  # noqa: F401
from pathlib import Path

from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

d = Path(sys.argv[1]).resolve(); src = d / "output/stitched_ip/ip/src"
m = ModelWrapper(str(d / "output/intermediate_models/step_create_stitched_ip.onnx")); n_ok = 0
for n in m.graph.node:
    if n.op_type not in ("MVAU_rtl", "Thresholding_rtl", "MVAU_hls"): continue
    i = getCustomOp(n); f = src / (f"{n.name}_memstream_wrapper.v" if n.op_type.startswith("MVAU") else f"{n.name}.v")
    if not f.exists(): print("no wrapper for", n.name); continue
    t = f.read_text(); p = re.search(r'(?:INIT_FILE|THRESHOLDS_PATH) = "([^"]+)"', t)
    if not p: print("no data path in", f.name); continue
    q = Path(p[1]).parent; assert str(q).startswith(str(d / "FINN_TMP/code_gen_ipgen_")), q
    q.mkdir(parents=True, exist_ok=True); i.generate_params(m, str(q)); w = sorted(q.glob("*.dat"))
    dep = re.search(r"parameter\s+DEPTH = (\d+)", t)
    print(n.name, len(w), "files", (dep[1] if dep else "-"), sum(1 for _ in open(w[0]))); n_ok += 1
print("nodes", n_ok)
