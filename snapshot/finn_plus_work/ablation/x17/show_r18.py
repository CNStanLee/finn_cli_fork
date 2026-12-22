import json
B="/mnt/data6/finn_plus_work/"
for n,p in [("N:M only 8000",B+"paper_builds/r18_1of4_8k")]+[(f"layer by layer {f}",B+f"ablation/dse_mid/r18_auto@{f}") for f in (8000,2000,500)]+[(f"segment {f}",B+f"ablation/x17/r18_segment@{f}") for f in (12000,8000,2000,500)]:
    try: e=json.load(open(p+"/output/report/estimate_layer_resources.json"))
    except Exception: print(n,"-"); continue
    t=e["total"]; f=[round(e[k]["LUT"]) for k in e if "Fused" in k]
    print(f"{n:24s} LUT {t['LUT']:.0f} B18 {t['BRAM_18K']:.0f} DSP {t['DSP']:.0f} eq {t['LUT']+288*t['BRAM_18K']+4608*t.get('URAM',0):.0f} fused {f}")
