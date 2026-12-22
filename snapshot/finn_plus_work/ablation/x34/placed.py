"""Placed designs of X34 (or of another folder: placed.py x35) next to their estimates. eq: LUT + 288 RAMB18 + 4608 URAM."""
import glob, json, os, sys
A = "/mnt/data6/finn_plus_work/ablation/" + (sys.argv[1] if len(sys.argv) > 1 else "x34") + "/"
for f in sorted(glob.glob(A + "real_*/output/report/ooc_synth_and_timing.json"), key=lambda f: (f.split("/real_")[1].split("/")[0].split("_", 1)[1].split("@")[0], int(f.split("@")[1].split("/")[0]), f)):
    n = f.split("/")[-4]; j = json.load(open(f)); e = json.load(open(A + n.replace("real_", "est_") + "/output/report/estimate_layer_resources.json"))["total"]
    b = j["BRAM_18K"] + 2 * j["BRAM_36K"]; q = j["LUT"] + 288 * b + 4608 * j["URAM"]; eb = e.get("BRAM_18K", 0); eq = e["LUT"] + 288 * eb + 4608 * e.get("URAM", 0)
    v = os.listdir(A + n + "/output/verification_output") if os.path.isdir(A + n + "/output/verification_output") else []
    print(f"{n[5:]:38s} LUT {j['LUT']:6d} B18 {b:3d} DSP {j['DSP']:3d} FF {j['FF']:6d} eq {q:7d} | est {e['LUT']:7.0f} {eb:4.0f} eq {eq:7.0f} ratio {q / eq:.2f} | {j['fmax_mhz']:.0f} MHz {j['total_power_W']:.2f} W | ok {sum('SUCCESS' in x for x in v)} fail {sum('FAIL' in x for x in v)}")
