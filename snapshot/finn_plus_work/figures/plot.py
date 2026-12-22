"""Draw the FlowSparse figures from data.json (collect.py): fig_x1, fig_x2, fig_x12, fig_x13, fig_x16 as PDF (paper) and SVG (page).
usage: python plot.py"""
import json, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("data.json")); B = "/mnt/data6/finn_plus_work"
BL, OR, AQ, YE = "#257de0", "#f47230", "#00b894", "#f2a600"; INK, MUT, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": "#999999", "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "path", "lines.linewidth": 1.6, "lines.markersize": 5})
def save(f, n): f.savefig(n + ".pdf", bbox_inches="tight", pad_inches=.03); f.savefig(n + ".svg", bbox_inches="tight", pad_inches=.06, facecolor="white"); f.savefig(n + ".png", dpi=170, bbox_inches="tight", pad_inches=.06, facecolor="white"); plt.close(f)
mk = dict(markeredgecolor="white", markeredgewidth=.8)
# X1: patterns on one 256x64 layer, ratio to the dense layer at the same throughput (dense: Table I of the long paper)
dense = {2: (3356, 15), 4: (4877, 29)}
f, ax = plt.subplots(2, 2, figsize=(5.2, 3.9), sharex=True, sharey="row")
P = {(q["wbits"], q["mask"], q["n"], q["m"]): q for q in D["x1"] if (q["mw"], q["mh"]) == (256, 64) and q["variant"] != "dense" and (q["dir"] in ("x1a", "x1b", "lane_short"))}
for c, w in enumerate((2, 4)):
    for r, key in enumerate(("LUT", "B18")):
        a = ax[r][c]; a.axhline(1, color=MUT, lw=.9, ls=(0, (4, 2)))
        for mask, col, m, lab, pts in (("random", AQ, "s", "Unstructured", ((2, 4), (1, 4))), ("adj", OR, "^", "Conventional N:M", ((2, 4), (1, 4))), ("lane", BL, "o", "Lane-aligned N:M (ours)", ((2, 4), (1, 4), (1, 8), (1, 16)))):
            q = [(100 * (1 - n / g), P[(w, mask, n, g)][key] / dense[w][r]) for n, g in pts if (w, mask, n, g) in P]
            a.plot(*zip(*q), color=col, marker=m, label=lab, ms=7 if mask == "random" else 5, clip_on=False, zorder=3, **mk)
        a.set_ylim(0, 2.6 if r == 0 else 3.6); a.set_xlim(47, 97); a.set_xticks([50, 75, 87.5, 93.75], ["50%\n2:4", "75%\n1:4", "88%\n1:8", "94%\n1:16"])
        if r == 0: a.set_title(f"{w}-bit weights" + (" (dense also uses 64 DSPs)" if w == 4 else ""), loc="left")
        if c == 0: a.set_ylabel(("LUTs" if r == 0 else "Block RAM") + " / dense")
        if (r, c) == (0, 0): a.text(94, 1.04, "dense layer", ha="right", va="bottom", color=MUT, fontsize=7.5)
h, l = ax[0][0].get_legend_handles_labels(); f.legend(h[::-1], l[::-1], ncol=3, loc="lower center", bbox_to_anchor=(.5, .95)); [a.set_xlabel("Zero weights") for a in ax[1]]; f.tight_layout(h_pad=1); save(f, "fig_x1")
# X2: ladder
names = {"L_d1w8g_a4_s90": "JSC, 8-bit", "u4g_a4_s90_i8": "JSC, 4-bit", "d2w8_a4_s85_i8": "JSC large, 8-bit", "N_h64_w2a2_s95": "UNSW-NB15, 2-bit*", "N_h64_w4a3_s95": "UNSW-NB15, 4-bit*"}
lv = ["L0", "L1", "L2", "L3", "L4", "L5", "L7"]; f, ax = plt.subplots(2, 5, figsize=(7.2, 3.1), sharex=True)
for c, (n, t) in enumerate(names.items()):
    for r, (key, sc) in enumerate((("LUT", 1e3), ("lat", 1))):
        a = ax[r][c]; a.grid(axis="x", visible=False); v = [D["x2"][n].get(k, {}).get(key) for k in lv]
        for i, y in enumerate(v):
            if y is None: a.annotate("pending", (i, 0), xytext=(0, 3), textcoords="offset points", rotation=90, ha="center", va="bottom", fontsize=7, color=MUT); continue
            a.bar(i, y / sc, width=.72, color=BL)
            if i in (0, 1, 6) and not (i == 1 and v[0]): a.text(i, y / sc, f"{y / sc:.1f}" if r == 0 else str(y), ha="center", va="bottom", fontsize=7)
        a.set_xticks(range(7), lv); a.tick_params(axis="x", length=0); a.margins(y=.14)
        if r == 0: a.set_title(t, loc="left")
        if c == 0: a.set_ylabel("LUTs (thousand)" if r == 0 else "Latency (cycles)")
f.tight_layout(w_pad=.6)
f.text(.01, -.03, "* L0 to L2 take each 0/1 input as 2 bits, L3 to L7 as 1 bit, so part of the step from L2 to L3 is the input type.", fontsize=7.5, color=MUT, ha="left", va="top")
save(f, "fig_x2")
# X12: RISC-V
def io(p):
    v = [int(x) for x in re.findall(r"^IO (\d+)", open(p).read(), re.M)]; i = v.index(1); n = v[i + 1]; d = {}; i += 2
    while i + 1 < len(v): d[v[i]] = v[i + 1]; i += 2
    return n, d
R = B + "/cpu_offload/riscv"; mac = {}
for n in ("u4_a4_s50_i6", "u4_a4_s90_i8", "u4_a4_s97_i8", "d1w8_a4_s85_i8", "L_d1w8g_a4_s90"): k, d = io(f"{R}/mac/{n}.log"); mac[n] = d[16] / k
f, ax = plt.subplots(1, 2, figsize=(5.2, 2.7), sharey=True)
S = {x["net"]: x for x in D["x12"]}
nl = json.load(open(B + "/jsc/nets/L_d1w8g_a4_s90.json")); z = 1 - sum(nl["nonzeros"]) / 4256
S["L_d1w8g_a4_s90"] = dict(net="L_d1w8g_a4_s90", zeros=z, csr=712505964 / 2e4, graph=175676602 / 2e4)
for a, pre, t in ((ax[0], ("u4",), "4-bit weights"), (ax[1], ("d1w8", "L_d1w8"), "8-bit weights")):
    s = sorted((x for x in S.values() if x["net"].startswith(pre)), key=lambda x: x["zeros"])
    a.axhline(155.207, color=MUT, lw=1.2, ls=(0, (4, 2))); X = [100 * x["zeros"] for x in s]
    a.plot(X, [x["csr"] / 1e3 for x in s], color=OR, marker="^", label="CSR loops, tuned", **mk); a.plot(X, [x["graph"] / 1e3 for x in s], color=BL, marker="o", label="Adder graph", **mk)
    q = [x for x in s if x["net"] in mac]; a.plot([100 * x["zeros"] for x in q], [mac[x["net"]] / 1e3 for x in q], color=AQ, marker="s", label="Loop-free multiply-add", **mk)
    a.set_yscale("log"); a.set_yticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"]); a.minorticks_off(); a.set_ylim(1.7, 230); a.set_title(t, loc="left"); a.set_xlabel("Zero weights (%)")
ax[0].set_ylabel("Cycles per inference (thousand)"); ax[0].text(55, 163, "dense C loops", color=MUT, fontsize=7.5, va="bottom"); ax[0].legend(loc="lower left"); f.tight_layout(); save(f, "fig_x12")
json.dump({n: dict(zeros=S[n]["zeros"], csr=S[n]["csr"], graph=S[n]["graph"], mac=mac.get(n)) for n in S}, open("x12_points.json", "w"), indent=1)
# X13: estimate against placed
f, a = plt.subplots(figsize=(3.4, 3.2)); L = [500, 12000]
a.fill_between(L, [.85 * x for x in L], [1.15 * x for x in L], color="#eeeeee", lw=0, zorder=0); a.plot(L, L, color=MUT, lw=.9, zorder=1)
for mode, col, m, lab in (("nm", OR, "^", "N:M units only"), ("single", AQ, "s", "Chosen layer by layer"), ("segment", BL, "o", "Chosen by runs of layers")):
    q = [x for x in D["x13"] if x["mode"] == mode]; a.scatter([x["lut"] for x in q], [x["est"] for x in q], s=34, c=col, marker=m, edgecolors="white", linewidths=.8, label=lab, zorder=3)
a.set_xscale("log"); a.set_yscale("log"); t = [500, 1000, 2000, 5000, 10000]; a.set_xticks(t, [f"{x:,}" for x in t]); a.set_yticks(t, [f"{x:,}" for x in t]); a.minorticks_off(); a.set_xlim(L); a.set_ylim(L)
a.set_xlabel("LUTs after place and route"); a.set_ylabel("Estimated LUTs"); a.legend(loc="upper left"); a.text(640, 520, "±15%", ha="left", va="bottom", color=MUT, fontsize=7.5); save(f, "fig_x13")
# X16: front ends, JSC, 5 ns
f, a = plt.subplots(figsize=(3.4, 2.7))
def front(q):
    o = []
    for x in sorted(q, key=lambda x: (x["LUT"], -x["acc"])):
        if not o or x["acc"] > o[-1]["acc"]: o.append(x)
    return o
hg = [x for x in D["x16_hgq"] if x["data"] == "jsc" and x["name"].endswith("_da3")]; pr = [x for x in D["x16_pruned"] if x["name"].endswith("_da3") and not x["name"].startswith("N_") and 74.7 < x["acc"] < 80 and x["wns"] >= 0]
F = {"hgq": front([x for x in hg if x["wns"] >= 0]), "pruned": front(pr)}; miss = [x for x in hg if x["wns"] < 0]
a.plot([x["LUT"] / 1e3 for x in F["pruned"]], [x["acc"] for x in F["pruned"]], color=OR, marker="^", label="Per-layer widths, pruned", **mk); a.plot([x["LUT"] / 1e3 for x in F["hgq"]], [x["acc"] for x in F["hgq"]], color=BL, marker="o", label="Per-weight widths (HGQ)", **mk)
for x in miss: a.plot(x["LUT"] / 1e3, x["acc"], "o", mfc="white", mec=BL, mew=1.2); a.annotate(f"misses 5 ns\nby {-x['wns']:.2f} ns", (x["LUT"] / 1e3, x["acc"]), xytext=(-4, -9), textcoords="offset points", ha="center", va="top", fontsize=7, color=MUT)
a.set_xlabel("LUTs (thousand)"); a.set_ylabel("Accuracy (%)"); a.set_xlim(0, 7.4); a.set_ylim(74.5, 76.4); a.legend(loc="lower right"); save(f, "fig_x16")
print("X16 fronts", {k: [(x["name"], round(x["acc"], 2), x["LUT"]) for x in v] for k, v in F.items()}, "miss", [(x["name"], x["wns"]) for x in miss])
e = [x["est"] / x["lut"] for x in D["x13"]]; print("X13 est/placed LUT", len(e), round(min(e), 2), round(max(e), 2), "within 15%:", sum(.85 <= q <= 1.15 for q in e), "BRAM exact:", sum(x["b18"] == x["eb18"] for x in D["x13"]))
print("X12", {n: (round(100 * S[n]["zeros"], 1), round(S[n]["csr"]), round(S[n]["graph"]), round(mac[n]) if n in mac else None) for n in S})
print("X1", {k: (round(v["LUT"] / dense[k[0]][0], 2), round(v["B18"] / dense[k[0]][1], 2)) for k, v in P.items()})
