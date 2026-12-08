"""Summarize the builds written by make_ablation.py. usage: summarize_ablation.py <root>"""
import json
import sys
from pathlib import Path

from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

ORDER = ["dense", "sparse", "sparse_regroup", "da", "da_unroll", "hybrid"]
root = Path(sys.argv[1])
rows = []
for point in sorted(p for p in root.iterdir() if p.is_dir()):
    for d in sorted((p for p in point.iterdir() if p.is_dir()), key=lambda p: ORDER.index(p.name) if p.name in ORDER else 99):
        row = {"point": point.name, "variant": d.name}
        rep = d / "output" / "report"
        model_path = d / "output" / "intermediate_models" / "step_generate_estimate_reports.onnx"
        if not model_path.is_file():
            row["status"] = "failed" if (d / "result.txt").is_file() else "not run"
            rows.append(row)
            continue
        perf = json.loads((rep / "estimate_network_performance.json").read_text())
        res = json.loads((rep / "estimate_layer_resources.json").read_text())
        row.update(status="ok", est_cycles=perf["max_cycles"], est_LUT=res["total"]["LUT"], est_BRAM18=res["total"]["BRAM_18K"], est_DSP=res["total"]["DSP"])
        m = ModelWrapper(str(model_path))
        layers = []
        for n in m.graph.node:
            if not n.op_type.startswith("MVAU"):
                continue
            i = getCustomOp(n)
            kind = "H" if n.op_type == "MVAU_hls" else "D" if i.get_nodeattr("mem_mode") == "internal_embedded" else "S" if i.get_nodeattr("weight_format") == "sfcsr" else "R"
            if kind == "S" and i.get_nodeattr("sfcsr_regroup"):
                kind = "Sr"
            layers.append(f"{kind}{i.get_nodeattr('PE')}x{i.get_nodeattr('SIMD')}")
        row["layers"] = " ".join(layers)
        ooc = rep / "ooc_synth_and_timing.json"
        if ooc.is_file():
            data = json.loads(ooc.read_text())
            row.update({k: data.get(k) for k in ("LUT", "FF", "DSP", "BRAM_36K", "BRAM_18K", "fmax_mhz")})
        sim = rep / "rtlsim_performance.json"
        if sim.is_file():
            row["rtlsim_cycles"] = json.loads(sim.read_text())[0]["intervals"][0]
        times = rep / "time_per_step.json"
        if times.is_file():
            t = json.loads(times.read_text())
            row["t_hardware"], row["t_total"] = t.get("step_generate_hardware"), t.get("total_build_time")
        ver = d / "output" / "verification_output"
        if ver.is_dir():
            names = [p.name for p in ver.iterdir() if p.suffix == ".npy"]
            row["verify"] = f"{sum('SUCCESS' in n for n in names)}/{len(names)}"
        rows.append(row)
(root / "summary.json").write_text(json.dumps(rows, indent=1))
last = None
for r in rows:
    if r["point"] != last:
        print(f"\n{r['point']}")
        last = r["point"]
    if r["status"] != "ok":
        print(f"  {r['variant']:15s} {r['status']}")
        continue
    line = f"  {r['variant']:15s} est: cyc={r['est_cycles']:6d} LUT={r['est_LUT']:7.0f} BRAM18={r['est_BRAM18']:5.0f} | {r['layers']}"
    if "LUT" in r:
        line += f"\n  {'':15s} synth: LUT={r['LUT']} FF={r['FF']} RAMB36={r['BRAM_36K']}+{r['BRAM_18K']}x18 DSP={r['DSP']} fmax={r['fmax_mhz']:.0f}"
        line += f" rtlsim cyc={r.get('rtlsim_cycles')} verify={r.get('verify')} build={r.get('t_total')}s (hardware {r.get('t_hardware')}s)"
    print(line)
