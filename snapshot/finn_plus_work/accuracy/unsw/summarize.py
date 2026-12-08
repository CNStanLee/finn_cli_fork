"""Summary of UNSW-NB15 builds: resources, RTL-simulated interval and throughput, verification,
implementation of every MVAU (H: HLS, R: RTL dense, S: sparse RTL, D: DA unrolled) with PE x SIMD.
usage (FINN env): python summarize.py BUILD_DIR..."""
import json, sys
from pathlib import Path
from finn.util.settings import initialize_dummy_settings
initialize_dummy_settings()
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
rows = []
for d in map(Path, sys.argv[1:]):
    r = d / "output" / "report"
    row = {"build": d.name, "result": (d / "result.txt").read_text().split() if (d / "result.txt").exists() else None}
    if (r / "ooc_synth_and_timing.json").is_file():
        o = json.loads((r / "ooc_synth_and_timing.json").read_text())
        row.update(LUT=o["LUT"], FF=o["FF"], BRAM18=o["BRAM_36K"] * 2 + o["BRAM_18K"], DSP=o["DSP"], fmax=round(o["fmax_mhz"]), power=o.get("total_power_W"))
    if (r / "rtlsim_performance.json").is_file():
        p = json.loads((r / "rtlsim_performance.json").read_text())[0]
        row.update(interval=p["intervals"][0], latency=p.get("latency_cycles"), fps_clk=p.get("throughput_fps"))
        if "fmax" in row:
            row["fps_fmax"] = round(row["fmax"] * 1e6 / row["interval"])
    ver = d / "output" / "verification_output"
    if ver.is_dir():
        names = [x.name for x in ver.iterdir()]
        row.update(verify_ok=sum("SUCCESS" in n for n in names), verify_fail=sum("FAIL" in n for n in names))
    mp = d / "output" / "intermediate_models" / "step_generate_estimate_reports.onnx"
    if mp.is_file():
        m = ModelWrapper(str(mp))
        def kind(n, i):
            if n.op_type == "MVAU_rtl" and i.get_nodeattr("weight_format") == "sfcsr":
                return "S"
            if n.op_type == "MVAU_rtl" and i.get_nodeattr("mem_mode") == "internal_embedded":
                return "D"
            return "R" if n.op_type == "MVAU_rtl" else "H"
        row["layers"] = " ".join(f"{kind(n, getCustomOp(n))}{getCustomOp(n).get_nodeattr('PE')}x{getCustomOp(n).get_nodeattr('SIMD')}"
                                 for n in m.graph.node if n.op_type.startswith("MVAU"))
    rows.append(row)
    print(json.dumps(row))
