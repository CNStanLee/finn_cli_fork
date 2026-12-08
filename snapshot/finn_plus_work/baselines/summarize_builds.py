"""Summarize the dense and sparse builds of each network written by make_configs.py."""
import json
import sys
from pathlib import Path

from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

root = Path(sys.argv[1])
rows = []
for net in sorted(p for p in root.iterdir() if p.is_dir()):
    for variant in ("dense", "sparse"):
        d = net / variant
        row = {"network": net.name, "variant": variant}
        result = (d / "result.txt").read_text().split() if (d / "result.txt").is_file() else ["?", "0"]
        row["exit"], row["seconds"] = result[0], int(result[1])
        rep = d / "output" / "report"
        if not (rep / "estimate_network_performance.json").is_file():
            row["status"] = "failed"
            rows.append(row)
            continue
        perf = json.loads((rep / "estimate_network_performance.json").read_text())
        res = json.loads((rep / "estimate_layer_resources.json").read_text())
        row.update(status="ok", max_cycles=perf["max_cycles"], fps=perf.get("estimated_throughput_fps"),
                   est_LUT=res["total"]["LUT"], est_DSP=res["total"]["DSP"], est_BRAM18=res["total"]["BRAM_18K"])
        ooc = rep / "ooc_synth_and_timing.json"
        if ooc.is_file():
            data = json.loads(ooc.read_text())
            row.update({k: data.get(k) for k in ("LUT", "FF", "DSP", "BRAM_36K", "BRAM_18K", "fmax_mhz", "WNS")})
        sim = rep / "rtlsim_performance.json"
        if sim.is_file():
            data = json.loads(sim.read_text())
            row["rtlsim_fps"], row["rtlsim_interval"] = data[0].get("throughput_fps"), data[0]["intervals"][0]
        ver = d / "output" / "verification_output"
        if ver.is_dir():
            names = [p.name for p in ver.iterdir()]
            row["verify_ok"], row["verify_fail"] = sum("SUCCESS" in n for n in names), sum("FAIL" in n for n in names)
        m_path = d / "output" / "intermediate_models" / "step_generate_estimate_reports.onnx"
        if m_path.is_file():
            m = ModelWrapper(str(m_path))
            mv = [(n.op_type, getCustomOp(n)) for n in m.graph.node if n.op_type.startswith("MVAU")]
            def kind(t, i):
                return "S" if (t == "MVAU_rtl" and i.get_nodeattr("weight_format") == "sfcsr") else ("R" if t == "MVAU_rtl" else "H")
            zeros = weights = 0
            for n in m.graph.node:
                if n.op_type.startswith("MVAU"):
                    w = m.get_initializer(n.input[1])
                    if w is not None and getCustomOp(n).get_nodeattr("binaryXnorMode") == 0:
                        zeros += int((w == 0).sum())
                    if w is not None:
                        weights += w.size
            row.update(mvaus=len(mv), sparse_mvaus=sum(kind(t, i) == "S" for t, i in mv),
                       multipliers=int(sum(i.get_nodeattr("PE") * i.get_nodeattr("SIMD") for _, i in mv)),
                       layers=",".join(kind(t, i) + str(i.get_nodeattr("PE") * i.get_nodeattr("SIMD")) for t, i in mv),
                       mvau_zero_fraction=round(zeros / weights, 3) if weights else None)
        rows.append(row)
(root / "summary.json").write_text(json.dumps(rows, indent=1))
for r in rows:
    if r["status"] != "ok":
        print(f"{r['network']:18s} {r['variant']:6s} FAILED (exit {r['exit']}, {r['seconds']}s)")
        continue
    line = f"{r['network']:18s} {r['variant']:6s} cyc/frame={r['max_cycles']:8d} fps~{r['fps'] or 0:10.0f} estLUT={r['est_LUT']:8.0f} estDSP={r['est_DSP']:6.0f}"
    if "multipliers" in r:
        line += f" | zero={r['mvau_zero_fraction']} MVAUs={r['mvaus']} sparse={r['sparse_mvaus']} mult={r['multipliers']}"
    if "LUT" in r:
        line += f" | synth LUT={r['LUT']} FF={r['FF']} DSP={r['DSP']} BRAM36={r['BRAM_36K']} fmax={r['fmax_mhz']:.0f}"
    if "rtlsim_interval" in r:
        line += f" | rtlsim cyc/frame={r['rtlsim_interval']}"
    if "verify_ok" in r:
        line += f" | verify {r['verify_ok']} ok/{r['verify_fail']} fail"
    print(line)
