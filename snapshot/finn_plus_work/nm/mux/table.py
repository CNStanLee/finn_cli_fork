"""Results of the comparison of the group in time and the group in space (points.txt, d/*/result.json)."""
import json, os
R = "/mnt/data6/finn_plus_work/nm/mux/"
def load():
    out = {}
    for l in open(R + "points.txt"):
        n = l.split()[0]; p = f"{R}d/{n}/result.json"
        if os.path.exists(p) and os.path.getsize(p): out[n] = json.load(open(p))
    return out
if __name__ == "__main__":
    D = load()
    for l in open(R + "points.txt"):
        n = l.split()[0]; j = D.get(n)
        print(f"{n:28s}", "-" if not j else f"LUT {j['LUT']:6d} (logic {j['LOGIC']:6d} lutram {j['LUTRAM']:5d} srl {j['SRL']:5d}) FF {j['FF']:6d} B18 {j['B18']:4d} DSP {j['DSP']} fmax {j['fmax']:4d} lanes {j['lanes']} pe {j['pe']} W {j['mw']//j['lanes']} {'ok' if 'PASS' in j['tb'] else 'TB?? ' + j['tb'][:80]}")
