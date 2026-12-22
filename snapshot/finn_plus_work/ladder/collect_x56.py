"""X56: collect the fused designs of one generator version (tree run/x24-merge) on two bases, the adder graph alone and the complete accelerator with stream interfaces.
Reads ladder/x56/run.log, ladder/x24 and hgq/x24, writes figures/fused.json for plot_results.py and prints the rows of Tables 13 and 14.
usage: python3 collect_x56.py"""
import glob, json, os, re
import numpy as np
B = "/mnt/data6/finn_plus_work"; log = open(f"{B}/ladder/x56/run.log").read()
def res(d, clk):  # LUT, FF and slack of a finished place and route in d
    u = open(f"{d}/util.rpt").read(); g = lambda k: int(re.search(r"^\| %s\s*\|\s*(\d+)" % k, u, re.M).group(1)); w = float(open(f"{d}/wns.txt").read().split()[0])
    return dict(LUT=g("CLB LUTs\\*?"), FF=g("CLB Registers"), wns=w, fmax=round(1000 / (clk - w)), clk=clk)
def cyc(d): return json.loads(re.search(r"\{.*\}", open(f"{d}/lat.txt").readline()).group(0).replace("'", '"'))["LATENCY"]
def acc_int(n):
    r = [x["acc"] for x in json.load(open(f"{B}/figures/data.json"))["x16_pruned"] if x["name"].rsplit("_", 1)[0] == n]; return r[0] if r else None
def done(d): return os.path.exists(f"{d}/syn/util.rpt") and os.path.exists(f"{d}/syn/wns.txt") and os.path.exists(f"{d}/lat.txt") and "{" in open(f"{d}/lat.txt").readline()
def ok(d): v = os.listdir(f"{d}/out/verification_output"); return bool(v) and not any("FAIL" in x for x in v)
R = dict(complete={}, graph={}, ladder={})
HG = {x["name"].rsplit("_", 1)[0]: x["acc"] for x in json.load(open(f"{B}/figures/data.json"))["x16_hgq"]}  # exact accuracies; convert.log has four digits
for d in sorted(glob.glob(f"{B}/ladder/x24/*/p*_io")):
    n, clk = d.split("/")[-2], float(re.search(r"_c([\d.]+)_io", d).group(1)); s = f"{d}/syn" if os.path.exists(f"{d}/syn/util.rpt") else None
    if s: R["complete"][f"{n}@{clk}"] = dict(res(s, clk), cycles=cyc(d), acc=acc_int(n), checked=ok(d), kind="layer")
for d in sorted(glob.glob(f"{B}/ladder/x56/flow_*")):
    m = re.match(r"flow_(.*)_(b1|u2)$", os.path.basename(d))
    if done(d): R["complete"][m.group(1) + ("@5.0" if m.group(2) == "b1" else "@5.0u2")] = dict(res(f"{d}/syn", 5.0), cycles=cyc(d), acc=acc_int(m.group(1)), checked=ok(d), kind="layer")
for p, pat in ((f"{B}/hgq/x24", r"(\w+?)_([\d.]+)$"), (f"{B}/ladder/x56", r"hgq_(\w+?)_([\d.]+)$")):
    for d in sorted(glob.glob(p + "/*")):
        m = re.match(pat, os.path.basename(d))
        if m and done(d):
            a = float(re.search(r"accuracy ([\d.]+)", open(f"{d}/convert.log").read()).group(1)); R["complete"][f"{m.group(1)}@{float(m.group(2))}"] = dict(res(f"{d}/syn", float(m.group(2))), cycles=cyc(d), acc=HG.get(m.group(1), 100 * a), checked=ok(d), kind="weight")
for m in re.finditer(r"^core (\S+) ([\d.]+): LUT (\d+) FF (\d+) WNS (\S+) graph cycles(?: \[(\d+)\])?", log, re.M):
    n, clk = m.group(1), float(m.group(2)); R["graph"][n] = dict(LUT=int(m.group(3)), FF=int(m.group(4)), wns=float(m.group(5)), fmax=round(1000 / (clk - float(m.group(5)))), clk=clk, cycles=int(m.group(6)) if m.group(6) else None)
pair = {"jsc8_5": "L_d1w8g_a4_s90@5.0", "jsc4_5": "u4g_a4_s90_i8@5.0", "jscL_5": "d2w8_a4_s85_i8@5.0", "jsc8_2": "L_d1w8g_a4_s90@2.0", "uh565_2": "uh565@2.0", "ug853_2": "ug853@2.0", "uns2_5": "N_h64_w2a2_s95@5.0u2", "uns4_5": "N_h64_w4a3_s95@5.0u2", "u4a5_5": "u4_a5_s85_i8@5.0"}
for g, c in pair.items():
    if g in R["graph"] and c in R["complete"]:
        x, y = R["graph"][g], R["complete"][c]; x["complete"] = c; x["acc"] = y["acc"]
        if x["cycles"] is None: x["cycles"] = y["cycles"] - 6; x["cycles_from"] = "complete - 6"
        assert y["cycles"] - x["cycles"] == 6, (g, x, y)
D = json.load(open(f"{B}/figures/data.json"))["x2"]; core = {"L_d1w8g_a4_s90": "jsc8_5", "u4g_a4_s90_i8": "jsc4_5", "d2w8_a4_s85_i8": "jscL_5", "N_h64_w2a2_s95": "uns2_5", "N_h64_w4a3_s95": "uns4_5"}
for n, g in core.items():
    b = {k: dict(LUT=D[n][k]["LUT"], lat=D[n][k]["lat"]) for k in ("L0", "L1", "L2", "L3", "L4")}
    if n.startswith("N_"):  # the steps with 2-bit inputs, as the chains have
        for k in ("L3", "L4"):
            m = re.search(rf"^lad {n} {k}: .*? latency (\d+) sim latency (\d+) sim errors (\d+) .*?LUT (\d+)", log, re.M)
            if m: assert m.group(1) == m.group(2) and m.group(3) == "0"; b[k] = dict(LUT=int(m.group(4)), lat=int(m.group(1)))
            else: b[k]["old"] = True
    if g in R["graph"]: b["graph"] = dict(LUT=R["graph"][g]["LUT"], lat=R["graph"][g]["cycles"]); b["flow"] = dict(LUT=R["complete"][pair[g]]["LUT"], lat=R["complete"][pair[g]]["cycles"])
    R["ladder"][n] = b
json.dump(R, open(f"{B}/figures/fused.json", "w"), indent=1)
if __name__ == "__main__":
    print("complete accelerators"); [print(f"  {k:24s} {v['kind']:7s} acc {v['acc']:.2f}  LUT {v['LUT']:6d} FF {v['FF']:6d} {v['fmax']:4d} MHz {v['cycles']:3d} cycles {1000 * v['cycles'] / v['fmax']:5.1f} ns checked {v['checked']}") for k, v in sorted(R["complete"].items(), key=lambda t: (t[1]["kind"], t[0]))]
    print("graphs alone"); [print(f"  {k:10s} acc {v.get('acc')}  LUT {v['LUT']:6d} FF {v['FF']:6d} {v['fmax']:4d} MHz {v['cycles']} cycles" + (f" {1000 * v['cycles'] / v['fmax']:5.1f} ns" if v["cycles"] else "")) for k, v in R["graph"].items()]
    print("ladder (LUT / cycles)"); [print(f"  {n:16s}", "  ".join(f"{k} {x['LUT']}/{x['lat']}" + ("*" if x.get("old") else "") for k, x in b.items())) for n, b in R["ladder"].items()]
