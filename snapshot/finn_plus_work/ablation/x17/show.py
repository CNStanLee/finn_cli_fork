import json
B="/mnt/data6/finn_plus_work/ablation/x17/"
for f in (10000,100000,500000,1000000,2000000,3000000,5000000):
    r=[]
    for n in ("nm","single","segment"):
        p=B+f"est_{n}@{f}/output/report/"
        try: e=json.load(open(p+"estimate_layer_resources.json"))
        except Exception: r.append(n+" -"); continue
        t=e["total"]; k=[x for x in e if "MVAU" in x or "Fused" in x]
        r.append(f"{n}: {t['LUT']:.0f} LUT {t['BRAM_18K']:.0f} B18 eq {t['LUT']+288*t['BRAM_18K']:.0f} [{sum('Fused' in x for x in k)} fused, {sum('MVAU' in x for x in k)} mvau]")
    print(f," | ".join(r))
