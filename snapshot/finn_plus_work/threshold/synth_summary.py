"""Estimates against out-of-context synthesis for the validation points.

usage: synth_summary.py
LUT equivalents count a RAMB18 as 288 LUTs, as the flow does.
"""
import json
import glob

rows = [json.load(open(f)) for f in glob.glob("synth/*.json")]
order = {"dense": 0, "sparse": 1, "da": 2}
rows.sort(key=lambda r: (r["wbits"], order[r["variant"]], r["sparsity"]))
dense = {}
for r in rows:
    s = r["synth"]
    r["b18"] = 2 * s.get("BRAM_36K", 0) + s.get("BRAM_18K", 0)
    r["eq"] = s["LUT"] + 288 * r["b18"]
    if r["variant"] == "dense":
        dense[r["wbits"]] = r
print(
    f"{'point':16s} {'fold':>7s} {'cyc':>4s} | {'est LUT':>7s} {'B18':>3s} {'DSP':>3s} {'eq':>6s} |"
    f" {'LUT':>6s} {'FF':>6s} {'B18':>3s} {'DSP':>3s} {'LUTRAM':>6s} {'eq':>6s} {'fmax':>4s} |"
    f" {'est/act LUT':>11s} {'est/act eq':>10s} | vs dense: est eq, actual eq, actual LUT"
)
for r in rows:
    s, e = r["synth"], r["est"]
    d = dense.get(r["wbits"])
    rel = ""
    if d and r is not d:
        rel = (
            f"{r['est_eq'] / d['est_eq']:5.2f}x {r['eq'] / d['eq']:5.2f}x "
            f"{s['LUT'] / d['synth']['LUT']:5.2f}x"
        )
    name = f"w{r['wbits']} {r['variant']} {r['sparsity']:.0%}" if r["variant"] != "dense" else f"w{r['wbits']} dense"
    print(
        f"{name:16s} {r['pe']:3d}x{r['simd']:<3d} {r['cycles']:4d} | {e['LUT']:7.0f} {e['BRAM_18K']:3.0f}"
        f" {e['DSP']:3.0f} {r['est_eq']:6.0f} | {s['LUT']:6d} {s['FF']:6d} {r['b18']:3d} {s['DSP']:3d}"
        f" {s.get('LUTRAM', 0):6d} {r['eq']:6d} {s['fmax_mhz']:4.0f} | {e['LUT'] / s['LUT']:11.2f}"
        f" {r['est_eq'] / r['eq']:10.2f} | {rel}"
    )
