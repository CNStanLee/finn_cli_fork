"""Collect the results of the local microbenchmark_sparse sweep into one table (JSON + text)."""
import json
import sys
from pathlib import Path

work = Path(sys.argv[1])
rows = []
for worker in sorted(work.glob("w[0-9]")):
    tags = json.loads((worker / "tags.json").read_text())
    cfgs = json.loads((worker / "cfg.yml").read_text())
    outs = sorted((worker / "bench_output").glob("*/build_artifacts/runs_output"))
    if not outs:
        continue
    for run_id, (tag, cfg) in enumerate(zip(tags, cfgs)):
        reports = outs[-1] / f"run_{run_id}" / "reports"
        row = {"tag": tag, "worker": worker.name, "run": run_id}
        row.update({k: v[0] for k, v in cfg.items() if k in ("backend", "weight_format", "res_type", "idt", "wdt", "mw", "mh", "sf", "nf", "sparsity_amount")})
        def load(name):
            f = reports / name
            return json.loads(f.read_text()) if f.is_file() else None
        info, ooc, est, cyc, perf = (load(n) for n in ("dut_info.json", "ooc_synth_and_timing.json", "estimate_layer_resources.json", "estimate_layer_cycles.json", "rtlsim_performance.json"))
        row["ok"] = ooc is not None
        if info:
            row.update({k: info.get(k) for k in ("simd", "pe", "dense_steps", "sfcsr_beats", "zero_weights")})
        if ooc:
            row.update({k: ooc.get(k) for k in ("LUT", "FF", "DSP", "BRAM_36K", "BRAM_18K", "LUTRAM", "SRL", "WNS", "fmax_mhz")})
        if est:
            node = next(k for k in est if k != "total")
            row.update({"est_LUT": est[node]["LUT"], "est_DSP": est[node]["DSP"], "est_BRAM_18K": est[node]["BRAM_18K"]})
        if cyc:
            row["est_cycles"] = next(iter(cyc.values()))
        if perf:
            row["rtlsim_interval"] = perf[0]["intervals"][0]
        rows.append(row)
(work / "results.json").write_text(json.dumps(rows, indent=1))
print(f"{len(rows)} runs, {sum(r['ok'] for r in rows)} with synthesis results")
hdr = f"{'variant':<11}{'types':<10}{'MWxMH':>7}{'PE':>4}{'SIMD':>5}{'sp':>5}{'steps':>6}{'beats':>6}{'cyc/frame':>10}{'rtlsim':>8}{'LUT':>7}{'FF':>7}{'DSP':>5}{'BRAM18':>7}{'fmax':>6}{'estLUT':>8}{'est/meas':>9}"
print(hdr)
def key(r):
    return (r["idt"], r["mw"], -r.get("pe", 0), -r.get("simd", 0), r.get("weight_format") != "sfcsr", r["backend"], r["sparsity_amount"])
for r in sorted(rows, key=key):
    kind = ("sparse" + ("/" + r["res_type"] if r.get("res_type") else "")) if r.get("weight_format") == "sfcsr" else "dense " + r["backend"]
    if not r["ok"]:
        print(f"{kind:<11}{r['idt'] + 'x' + r['wdt']:<10} {r['tag']}  FAILED")
        continue
    bram18 = 2 * (r.get("BRAM_36K") or 0) + (r.get("BRAM_18K") or 0)
    print(f"{kind:<11}{r['idt'][:5] + 'x' + r['wdt'][:4]:<10}{str(r['mw']) + 'x' + str(r['mh']):>7}{r['pe']:>4}{r['simd']:>5}{r['sparsity_amount']:>5}{r['dense_steps']:>6}{r['sfcsr_beats']:>6}{r.get('est_cycles', 0):>10}{str(r.get('rtlsim_interval', '-')):>8}{r['LUT']:>7}{r['FF']:>7}{r['DSP']:>5}{bram18:>7}{r['fmax_mhz']:>6.0f}{r.get('est_LUT', 0):>8}{r.get('est_LUT', 0) / r['LUT']:>9.2f}")
