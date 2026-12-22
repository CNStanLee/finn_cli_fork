"""Collect the data of the FlowSparse figures (X1, X2, X12, X13, X16) from the raw build and simulation files into data.json.
usage: python3 collect.py"""
import glob, json, re
from pathlib import Path
B = Path("/mnt/data6/finn_plus_work")
def util(d, clk=5.0):
    t = (Path(d) / "util.rpt").read_text()
    r = lambda k: float(re.search(r"\|\s*" + re.escape(k) + r"\s*\|\s*([\d.]+)\s*\|", t).group(1))
    w = Path(d) / "wns.txt"
    return dict(LUT=int(r("CLB LUTs")), FF=int(r("CLB Registers")), B18=int(2 * r("Block RAM Tile")), DSP=int(r("DSPs")), wns=float(w.read_text()) if w.exists() else None)
out = {}
# X2: ladder. L0 to L2 from the build flow, L3 to L7 from the generator
lat = {}
for m in re.finditer(r"^(\S+) (L\d s?|L\ds?): cost \S+ latency (\d+)", (B / "ladder/run.log").read_text(), re.M): lat[(m[1], m[2])] = int(m[3])
nets = {"L_d1w8g_a4_s90": "JSC 8-bit, 90%", "u4g_a4_s90_i8": "JSC 4-bit, 90%", "d2w8_a4_s85_i8": "JSC 8-bit large, 85%", "N_h64_w2a2_s95": "UNSW-NB15 2-bit", "N_h64_w4a3_s95": "UNSW-NB15 4-bit"}
def chainlat(p):
    m = re.search(r"LATENCY\D+(\d+)", Path(p).read_text()) if Path(p).exists() else None
    return int(m[1]) if m else None
x2 = {}
for n in nets:
    r = {}; c = B / "ladder/chain" / n; j = B / "jsc_chain" / n
    for lv, cand in (("L0", [(c, "uns"), (j, "uns")]), ("L1", [(c, "L1"), (j, "da")]), ("L2", [(c, "L2")])):
        for base, v in cand:
            if (base / f"syn_{v}/util.rpt").exists(): r[lv] = util(base / f"syn_{v}") | {"lat": chainlat(base / f"lat_{v}.txt"), "src": f"{base}/syn_{v}"}; break
    for lv in ("L3", "L4", "L5", "L6s", "L7"):
        d = B / f"ladder/syn/{n}_{lv}"
        if (d / "util.rpt").exists(): r[lv] = util(d) | {"lat": lat.get((n, lv))}
    x2[n] = r
out["x2"] = x2
# X12: JSC sweep (20,000 inputs), UNSW (1,000). IO 16 sum of cycles of the C loops, IO 32 of the adder graph
def io(p):
    v = [int(x) for x in re.findall(r"^IO (\d+)", Path(p).read_text(), re.M)]; n = v[v.index(1) + 1]; d = {}
    i = 2
    while i + 1 < len(v): d[v[i]] = v[i + 1]; i += 2
    return n, d
x12 = []
for p in sorted(glob.glob(str(B / "cpu_offload/riscv/sweep/*_i?.log"))):
    t = Path(p).read_text(); m = re.search(r'\{"net".*?\}\}', t); n, d = io(p)
    if m: k = json.loads(m[0]); x12.append(dict(net=k["net"], zeros=1 - k["nonzeros"] / k["weights"], csr=d[16] / n, graph=d[32] / n))
out["x12"] = x12
# X13: estimate against placed, the designs of X34 and the ResNet-18 builds
x13 = []
for f in sorted(glob.glob(str(B / "ablation/x34/real_*/output/report/ooc_synth_and_timing.json"))):
    n = f.split("/")[-4]; p = json.load(open(f)); e = json.load(open(f"{B}/ablation/x34/{n.replace('real_', 'est_')}/output/report/estimate_layer_resources.json"))["total"]
    x13.append(dict(name=n[5:], mode=n[5:].split("_")[0], lut=p["LUT"], est=e["LUT"], b18=p["BRAM_18K"] + 2 * p["BRAM_36K"], eb18=e.get("BRAM_18K", 0)))
out["x13"] = x13
# X16: front ends on JSC, 5 ns
x16 = []
for p in sorted(glob.glob(str(B / "hgq/x16/*.log"))):
    m = re.search(r'\{"ckpt".*\}', Path(p).read_text()); s = Path(p[:-4] + "_syn")
    if m and (s / "util.rpt").exists():
        k = json.loads(m[0]); x16.append(dict(name=Path(p).stem, data=k["data"], acc=k["accuracy"] * 100, **util(s)))
out["x16_hgq"] = x16
pr = []
for s in sorted(glob.glob(str(B / "jsc/syn/*"))):
    n = Path(s).name
    if not (Path(s) / "util.rpt").exists(): continue
    base = n.rsplit("_", 1)[0]; f = B / f"jsc/nets/{base}.json"
    if f.exists(): k = json.load(open(f)); pr.append(dict(name=n, acc=k["acc_int"] * 100, nnz=sum(k["nonzeros"]), **util(s)))
out["x16_pruned"] = pr
# X1: one layer, all patterns
x1 = []
for p in sorted(glob.glob(str(B / "nm/*/w*.json"))):
    k = json.load(open(p))
    if k.get("synth"): s = k["synth"]; x1.append({q: k.get(q) for q in ("name", "mw", "mh", "wbits", "n", "m", "mask", "variant", "cycles", "short_index", "op")} | dict(dir=p.split("/")[-2], LUT=s["LUT"], B18=2 * s["BRAM_36K"] + s["BRAM_18K"], DSP=s["DSP"], fmax=s["fmax_mhz"]))
out["x1"] = x1
json.dump(out, open("data.json", "w"), indent=1)
