"""Check the three-term LUT model on fused cores that were not used for the fit: HGQ models, UNSW 1:4 with comparators (layers of stitched designs)."""
import glob, json, os, re, sys
sys.argv = ["x"]
src = open("/mnt/data6/finn_plus_work/ablation/x31/fusedfit.py").read().split("rows = json.load")[0]
exec(src)


def detail(text):
    """bits of binary adders, ternary adders, comparators (a shift_adder of which only one bit is used) and the count of the rest"""
    out = dict(bin=0, ter=0, cmp=0, other={})
    used = {}
    for m in re.finditer(r"\bv(\d+)(\[[0-9:]+\])?", text):
        used.setdefault(m.group(1), set()).add(m.group(2))
    for m in re.finditer(r"wire \[(\d+):0\] v(\d+); \w+_da_core_([a-z_]+) #\(([^)]*)\) op_\d+ \(([^;]*)\);", text):
        kind, p, name = m.group(3), [int(x) for x in m.group(4).split(",")], m.group(2)
        if kind == "shift_adder":
            b0, b1, s0, s1, o, drop, sh, sub = p
            lo0, hi0, lo1, hi1 = 0, b0, sh, sh + b1
            if sh < 0:
                lo0, hi0, lo1, hi1 = -sh, b0 - sh, 0, b1
            w = min(max(hi0, hi1) - max(lo0, lo1), o)
            uses = [u for u in used[name] if u not in (f"[{o - 1}:0]", None)]
            top = {f"[{o - 1}:{o - 1}]", f"[{o - 1}]"}
            if uses and set(uses) <= top and used[name] <= top | {f"[{o - 1}:0]"} and text.count(f"v{name}[{o - 1}:0]") == 1:
                out["cmp"] += w
            else:
                out["bin"] += w
        elif kind == "ternary_adder":
            lows = sorted([p[3], p[7], p[11]])
            out["ter"] += max(1, p[-2] - max(0, lows[1]))
        else:
            out["other"][kind] = out["other"].get(kind, 0) + 1
    return out


def show(k, lut, f, note=""):
    est = 0.71 * f["bin"] + 1.17 * f["ter"] + 1.41 * f["cmp"]
    print(f"{k:44s} LUT {lut:6.0f} model {est:6.0f} {est / lut:.2f} | bin {f['bin']} ter {f['ter']} cmp {f['cmp']} {f['other']} {note}", flush=True)


for d in sorted(glob.glob(B + "hgq/x24/*_?.0") + glob.glob(B + "hgq/x25/*_?.0*")):
    t, rp = d + "/tmp.tar.zst", d + "/syn/util_hier.rpt"
    if not (os.path.exists(t) and os.path.exists(rp)):
        continue
    lut = None
    for l in open(rp):
        m = re.match(r"\|\s+inst\s+\|\s+FusedLayers_rtl_0 \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+)", l)
        if m:
            lut = int(m.group(1)) - int(m.group(4))
    if lut:
        show(d[len(B):], lut, detail(verilog(t, "FusedLayers_rtl_0")))
for d in (B + "ablation/x25/real_segment_UNSW_1of4@2000000", B + "ablation/x24/real_segment_d2w8_a4_s85_i8@5000000", B + "ablation/x24/real_segment_L_d1w8g_a4_s90@2000000", B + "ablation/x24/real_segment_u4_a4_s95_i7@2000000"):
    o = json.load(open(d + "/output/report/ooc_synth_and_timing.json"))
    fl = list(json.load(open(d + "/output/report/fused_layers.json")).values())[0]
    show(d[len(B):], o["LUT"], detail(verilog(d + "/FINN_TMP.tar.zst", "FusedLayers_rtl_0")), f"whole design, cost {fl['da_cost']:.0f} {fl['act_modes']}")
t = open(B + "ablation/x29/fused0/FusedLayers_rtl_0_da_core.v").read() + "".join(open(x).read() for x in glob.glob(B + "ablation/x29/fused0/*logic*.v"))
show("r18 layer 0", 25896, detail(t))
for n in ("L_d1w8g_a4_s90", "N_h64_w2a2_s95", "N_h64_w4a3_s95", "d2w8_a4_s85_i8", "u4g_a4_s90_i8"):
    show(n, json.load(open(CACHE))[f"ladder/x24/{n}/p5.0_c5.0_nf"]["lut"], detail(verilog(B + f"ladder/x24/{n}/p5.0_c5.0_nf/tmp.tar.zst", "FusedLayers_rtl_0")))
