"""2026-12-18: X44 against X42: estimated totals (LUT, RAMB18, LUT eq) of every design with weight memories up to 64 / 511 words in LUTRAM,
and the layers whose folding changed.  usage: python3 cmp44.py"""
import json
import os

A = "/mnt/data6/finn_plus_work/ablation/"


def load(d):
    r = d + "/output/report/"
    try:
        e = json.load(open(r + "estimate_layer_resources.json"))
    except OSError:
        return None
    t = e["total"]
    lane = json.load(open(r + "lane_nm_report.json")) if os.path.exists(r + "lane_nm_report.json") else {}
    fold = {k: (v["PE"], v["SIMD"]) for k, v in lane.items()}
    b = t.get("BRAM_18K", 0)
    return dict(LUT=t["LUT"], B18=b, URAM=t.get("URAM", 0), eq=t["LUT"] + 288 * b + 4608 * t.get("URAM", 0), fold=fold)


names = [os.path.basename(l.strip()) for l in open(A + "x42/est.txt")] + ["est_nm_r18@8000"]
base_dir = {n: A + "x42/" + n for n in names}
base_dir["est_nm_r18@8000"] = A + "reorder/est_nm_r18@8000"
changed = {64: 0, 511: 0}
missing = []
rows = []
for n in names:
    b = load(base_dir[n])
    v = {k: load(A + f"x44/lr{k}/" + n) for k in (64, 511)}
    if b is None or None in v.values():
        missing.append(n)
        continue
    d = {k: v[k]["eq"] / b["eq"] - 1 for k in v}
    for k in v:
        if abs(d[k]) > 1e-9:
            changed[k] += 1
    rows.append((d[64], d[511], n, b, v))
print(f"{len(rows)} designs compared, missing {missing}")
print(f"changed: up to 64 words {changed[64]}, up to 511 words {changed[511]}")
for d64, d511, n, b, v in sorted(rows):
    if abs(d64) < 1e-9 and abs(d511) < 1e-9:
        continue
    fl = [k for k in b["fold"] if b["fold"][k] != v[64]["fold"].get(k)]
    refold = ", ".join(str(k) + " " + str(b["fold"][k]) + "->" + str(v[64]["fold"].get(k)) for k in fl)
    print(f"  {n:42s} eq {b['eq']:9.0f} (LUT {b['LUT']:7.0f} B18 {b['B18']:4.0f})  lr64 {d64 * 100:+6.1f}% (LUT {v[64]['LUT']:7.0f} B18 {v[64]['B18']:4.0f})"
          f"  lr511 {d511 * 100:+6.1f}% (LUT {v[511]['LUT']:7.0f} B18 {v[511]['B18']:4.0f})  refolded@64: {refold}")
