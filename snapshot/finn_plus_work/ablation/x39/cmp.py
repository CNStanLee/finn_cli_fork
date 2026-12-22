import json, os, re
B = "/mnt/data6/finn_plus_work/ablation/"
def load(d):
    r = d + "/output/report/"
    e = json.load(open(r + "estimate_layer_resources.json")); a = json.load(open(r + "auto_folding_config.json"))
    f = [(n, a.get(n, {}).get("PE"), a.get(n, {}).get("SIMD"), a.get(n, {}).get("sfcsr_regroup")) for n in e if n.startswith(("MVAU", "Fused"))]
    t = e["total"]; return f, round(t["LUT"]), round(t["BRAM_18K"]), round(t.get("DSP", 0))
def eq(x): return x[1] + 288 * x[2]
same = ch = 0; miss = []
for t in open(B + "x39/est.txt").read().split():
    old = open(t + "/old.txt").read().strip()
    cand = [old, old.replace("/real_", "/est_")]
    try: n = load(t)
    except Exception as x: miss.append((os.path.basename(t), "new")); continue
    o = None
    for c in cand:
        try: o = load(c); break
        except Exception: pass
    if o is None: miss.append((os.path.basename(t), "old")); continue
    if o == n: same += 1; continue
    ch += 1
    placed = os.path.exists(old + "/output/report/ooc_synth_and_timing.json")
    print(f"{os.path.basename(t)[4:]:44s} old {o[1]}/{o[2]} eq {eq(o)} -> new {n[1]}/{n[2]} eq {eq(n)} ({100*(eq(n)/eq(o)-1):+.1f} %) {'PLACED' if placed else 'not placed'}")
    for x, y in zip(o[0], n[0]):
        if x != y: print("      ", x, "->", y)
    if len(o[0]) != len(n[0]): print("       units", len(o[0]), "->", len(n[0]))
print("same", same, "changed", ch, "missing", miss)
