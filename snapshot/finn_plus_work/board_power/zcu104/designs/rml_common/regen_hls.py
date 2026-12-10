#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""HLS sources of the RadioML stitched-IP nodes whose memory initialisation files are gone.

build_dense's FINN_TMP was cleaned after its OOC run: the HLS RTL of every node survives in the stitched project
(output/stitched_ip/.../ipshared), but the ROM contents it reads with $readmemh (code_gen_ipgen_*/project_*/sol1/
impl/ip/hdl/verilog/*.dat) do not. This writes FINN's own HLS code for those nodes (code_generation_ipgen of the
build's step_create_stitched_ip.onnx) into OUT_DIR/<code_gen dir name>/ with a csynth-only Tcl script; run
OUT_DIR/run_hls.sh (Vitis HLS, through scripts/job.sh) to synthesise them. prep_rtl.py then takes the .dat files
from there, after checking that the regenerated Verilog equals the build's.
usage (FINN env, PYTHONPATH of paper-rml2): regen_hls.py BUILD_DIR OUT_DIR [node names; default: all nodes whose
       ROM files are missing]"""
import re
import sys
from pathlib import Path

from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

from finn.util.settings import initialize_dummy_settings

initialize_dummy_settings()
b, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
st = b / "output" / "stitched_ip"
want = set(sys.argv[3:])
if not want:
    for f in st.glob("finn_vivado_stitch_proj.gen/sources_1/bd/finn_design/ipshared/*/hdl/verilog/*.v"):
        for p in re.findall(r'\$readmemh\("([^"]+)"', f.read_text(errors="replace")):
            if not Path(p).is_file():
                want.add(re.search(r"/project_([^/]+)/", p).group(1))
model = ModelWrapper(str(b / "output" / "intermediate_models" / "step_create_stitched_ip.onnx"))
lines = ["#!/bin/bash", "set -e", "source /tools/Xilinx/Vitis_HLS/2022.2/settings64.sh",
         "export FINN_CUSTOM_HLS=/mnt/data6/finn_plus_work/worktrees/paper-rml2/custom_hls"]
for n in model.graph.node:
    if n.name not in want:
        continue
    inst = getCustomOp(n)
    old = Path(inst.get_nodeattr("code_gen_dir_ipgen"))
    new = out / old.name
    new.mkdir(parents=True, exist_ok=True)
    inst.set_nodeattr("code_gen_dir_ipgen", str(new))
    inst.code_generation_ipgen(model, "xczu7ev-ffvc1156-2-e", 5.0)
    tcl = new / f"hls_syn_{n.name}.tcl"
    t = tcl.read_text()
    assert "export_design -format ip_catalog" in t
    tcl.write_text(t.replace("export_design -format ip_catalog\n", ""))   # the RTL and ROM files are made by csynth
    lines.append(f"cd {new} && vitis_hls -f {tcl} > {new}/vitis_hls.out 2>&1 && echo 'HLS DONE {n.name}'")
    print(f"{n.name}: {old.name} -> {new}")
(out / "run_hls.sh").write_text("\n".join(lines) + "\necho 'ALL HLS DONE'\n")
missing = want - {n.name for n in model.graph.node}
assert not missing, missing
