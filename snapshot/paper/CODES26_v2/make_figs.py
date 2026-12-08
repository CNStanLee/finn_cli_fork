"""Figures of Section IV (v2). All points are post-implementation results unless a comment says otherwise;
the numbers are those of the tables in sec4_experiments.tex.   python3 make_figs.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).parent / "fig"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Nimbus Roman No9 L", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": "#dddddd",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00a383", "#8a8a8a", "#111111"


def pts(ax, data, marker, color, size=4.5, hollow=False, zorder=3, **kw):
    x, y = zip(*data)
    if hollow:
        ax.plot(x, y, marker, ms=size, mfc="white", mec=color, mew=1.1, ls="none", zorder=zorder, **kw)
    else:
        ax.plot(x, y, marker, ms=size, color=color, mec="white", mew=0.5, ls="none", zorder=zorder, **kw)


def lab(ax, text, xy, dx=4, dy=4, ha="left", va="bottom", size=6.5):
    ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size, color=INK, zorder=6)


def handle(text, marker, color, hollow=False, size=5):
    if marker == "-":
        return Line2D([], [], color=color, lw=1.2, label=text)
    return Line2D([], [], marker=marker, ls="none", ms=size, mfc="white" if hollow else color, mec=color if hollow else "white",
                  mew=1.1 if hollow else 0.5, color=color, label=text)


# ------------------------------------------------------------------ UNSW-NB15 MLP: LUTs against throughput
# FINN [30]: rows of the earlier measurement (ZCU104). FINN+ dense / FlowSparse: this framework, ZCU104.
fig, ax = plt.subplots(figsize=(3.45, 2.75))
ax.set_xscale("log"); ax.set_yscale("log")
finn = [(10317.62, 2183), (106728, 1529), (1105632.72, 3049), (132013857.42, 13265), (518476433.79, 16131)]
ax.plot(*zip(*finn), "-", color=GRAY, lw=1.0, zorder=2); pts(ax, finn, "o", GRAY)
# FINN+ dense at the 10k, 100k, 1M and 5M FPS targets: Fmax / RTL-simulated interval (Table II)
dense = [(14589, 1922), (169267, 1670), (2.089e6, 5305), (6.657e6, 16781)]
ours_nm = [(626529, 807), (4.232e6, 1767)]            # lane-aligned 1:4 model (fine-tuned): 10k/100k (same design), 1M
ours_fold = [(8.32e6, 9100)]                           # 5M target, LUTsp x 4, pretrained model
ours_unrolled = [(2.92e8, 4372), (3.63e8, 5280), (5.46e8, 5631)]
ours_hgq = [(2.71e8, 608), (5.17e8, 635), (3.29e8, 329), (6.50e8, 353), (2.35e8, 361)]
ax.plot(*zip(*dense), "-", color=BLUE, lw=0.8, zorder=2)
pts(ax, dense, "s", BLUE)
pts(ax, ours_nm, "*", AQUA, size=8, zorder=5)
pts(ax, ours_fold, "*", AQUA, size=8, hollow=True, zorder=5)
pts(ax, ours_unrolled, "*", AQUA, size=8, hollow=True, zorder=4)
pts(ax, ours_hgq, "*", AQUA, size=8, zorder=5)
for (x0, y0), (x1, y1) in zip(dense, [ours_nm[0], ours_nm[0], ours_nm[1], ours_fold[0]]):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=AQUA, lw=0.8, shrinkA=4, shrinkB=5), zorder=4)
lab(ax, "FINN+ dense", (6.657e6, 16781), dx=-6, dy=0, ha="right", va="center")
lab(ax, "N:M, 10k and\n100k targets", (626529, 807), dx=0, dy=-6, ha="center", va="top")
lab(ax, "N:M, 1M,\n$-67\\%$", (4.232e6, 1767), dx=6, dy=-2, va="top")
lab(ax, "LUTsp, 5M,\n$-46\\%$", (8.32e6, 9100), dx=7, dy=0, va="center")
lab(ax, "fused,\n2-bit model", (2.92e8, 4372), dx=-7, dy=-1, ha="right", va="center")
lab(ax, "fused,\nHGQ model", (2.71e8, 608), dx=-6, dy=0, ha="right", va="center")
lab(ax, "FINN [30]", (1105632.72, 3049), dx=-5, dy=3, ha="right")
ax.set_xlim(5e3, 1.5e9); ax.set_ylim(250, 30000)
ax.set_xlabel("Throughput (FPS)"); ax.set_ylabel("LUTs")
ax.legend(handles=[handle("FINN [30]", "o", GRAY), handle("FINN+ dense", "s", BLUE), handle("FlowSparse, retrained (N:M or HGQ)", "*", AQUA, size=7),
                   handle("FlowSparse, 2-bit pretrained model", "*", AQUA, hollow=True, size=7)],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0)
fig.savefig(OUT / "fig_unsw_fps.pdf"); plt.close(fig)

# ------------------------------------------------------------------ JSC: accuracy against LUTs
fig, ax = plt.subplots(figsize=(3.45, 3.0))
ax.set_xscale("log")
lutnets = [(1243, 72.9, "AmigoLUT"), (2786, 72.5, "ReducedLUT"), (8535, 75.0, "NeuraLUT-Assemble"), (36484, 75.0, "PolyLUT-Add"),
           (37931, 71.8, "LogicNets"), (42742, 74.4, None), (58409, 74.9, None), (92357, 75.0, "NeuraLUT"), (246071, 75.1, "PolyLUT")]
qkeras = [(9149, 72.3), (39782, 74.8)]
finn = [(57893, 73.9)]
pub = [(2485, 75.9), (4129, 76.3), (3162, 75.9), (1540, 75.0)]          # da4ml RTL and HGQ, published
local = [(1537, 74.75), (2103, 75.05), (2580, 75.49), (5006, 75.86), (5134, 76.00), (6786, 76.17)]   # HGQ + da4ml flow, our setup
ours = [(1737, 74.78), (2647, 75.32), (3625, 75.79), (4998, 75.96), (5905, 76.20)]
pts(ax, [(p[0], p[1]) for p in lutnets], "^", GRAY)
pts(ax, qkeras, "o", GRAY)
pts(ax, finn, "s", BLUE)
pts(ax, pub, "D", ORANGE, size=4)
ax.plot(*zip(*local), "-", color=ORANGE, lw=0.9, zorder=2)
pts(ax, local, "D", ORANGE, hollow=True, size=4.5, zorder=4)
ax.plot(*zip(*ours), "-", color=AQUA, lw=1.2, zorder=3)
pts(ax, ours, "*", AQUA, size=8.5, zorder=5)
for x, y, t in lutnets:
    if t in ("AmigoLUT", "ReducedLUT"):
        lab(ax, t, (x, y), dx=4, dy=-2, va="top")
    elif t == "NeuraLUT-Assemble":
        lab(ax, t, (x, y), dx=-2, dy=-4, ha="center", va="top")
    elif t == "PolyLUT":
        lab(ax, t, (x, y), dx=0, dy=4, ha="center")
    elif t == "LogicNets":
        lab(ax, t, (x, y), dx=0, dy=-4, ha="center", va="top")
lab(ax, "QKeras [36]", (9149, 72.3), dx=0, dy=-5, ha="center", va="top")
lab(ax, "FINN [30]", (57893, 73.9), dx=5, dy=-1, va="center")
lab(ax, "da4ml / HGQ,\npublished", (2485, 75.9), dx=-5, dy=4, ha="right")
lab(ax, "This work", (1737, 74.78), dx=4, dy=-4, va="top")
ax.set_xlim(900, 4e5); ax.set_ylim(71.4, 76.9)
ax.set_xlabel("LUTs"); ax.set_ylabel("Accuracy (%)")
ax.legend(handles=[handle("LUT-based networks", "^", GRAY), handle("hls4ml (QKeras)", "o", GRAY), handle("FINN", "s", BLUE),
                   handle("HGQ / da4ml, published", "D", ORANGE), handle("HGQ + da4ml, our setup", "D", ORANGE, hollow=True),
                   handle("This work", "*", AQUA, size=7)],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3, columnspacing=1.0)
fig.savefig(OUT / "fig_jsc_pareto.pdf"); plt.close(fig)

# ------------------------------------------------------------------ UNSW-NB15: accuracy and latency against LUTs
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.5))
other = [(15949, 91.30, 10.5, "LogicNets"), (3336, 92.0, 9, "PolyLUT"), (345, 92.7, 1.5, "TreeLUT"), (6943, 94.70, 113, "q-InfoNEAT")]
pre = [(4372, 91.89, 34.2), (5280, 91.89, 30.3), (5631, 91.89, 40.3)]
front = [(329, 90.60, 12.2), (361, 90.76, 17.0), (608, 91.25, 14.7)]
rest = [(391, 90.69, 12.9), (454, 90.41, 12.8), (669, 91.08, 16.8), (708, 90.62, 16.5), (710, 90.56, 15.4), (905, 91.05, 17.0),
        (1127, 90.91, 17.1), (1190, 90.41, 17.4), (1252, 91.01, 17.5), (1501, 90.55, 17.6), (1967, 90.62, 16.8)]
fast = [(353, 90.60, 13.9), (635, 91.25, 17.4), (712, 90.62, 16.4), (1377, 91.01, 16.9)]
for ax, yi in ((a, 1), (b, 2)):
    ax.set_xscale("log")
    pts(ax, [(o[0], o[yi]) for o in other], "o", GRAY)
    pts(ax, [(p[0], p[yi]) for p in pre], "*", AQUA, size=7.5, hollow=True, zorder=4)
    pts(ax, [(p[0], p[yi]) for p in rest], "*", AQUA, size=6, zorder=4, alpha=0.5)
    pts(ax, [(p[0], p[yi]) for p in front], "*", AQUA, size=9, zorder=5)
    ax.set_xlim(200, 3e4); ax.set_xlabel("LUTs")
for x, y, _, t in other:
    if t == "PolyLUT":
        lab(a, t, (x, y), dx=-4, dy=4, ha="right")
    else:
        lab(a, t, (x, y), dx=5, dy=-2, va="center")
lab(a, "2-bit pretrained\nmodel, fused", (4372, 91.89), dx=-5, dy=-4, ha="right", va="top")
lab(a, "HGQ front end", (608, 91.25), dx=-5, dy=4, ha="right")
a.set_ylim(89.9, 95.2); a.set_ylabel("Accuracy (%)"); a.set_title("(a) Accuracy vs LUTs", loc="center")
b.set_yscale("log")
pts(b, [(p[0], p[2]) for p in fast], "*", AQUA, size=9, zorder=5)
pts(b, [(16131, 60)], "s", BLUE)
for x, _, y, t in other:
    lab(b, t, (x, y), dx=5, dy=-2, va="center")
lab(b, "FINN [30], dense", (16131, 60), dx=0, dy=-6, ha="center", va="top")
lab(b, "12–18 ns", (329, 12.2), dx=0, dy=-6, ha="center", va="top")
lab(b, "30–40 ns", (4372, 34.2), dx=-6, dy=0, ha="right", va="center")
b.set_ylim(0.9, 200); b.set_ylabel("Latency (ns)"); b.set_title("(b) Latency vs LUTs", loc="center")
fig.legend(handles=[handle("Prior work", "o", GRAY), handle("FINN, dense", "s", BLUE),
                    handle("This work, 2-bit pretrained model", "*", AQUA, hollow=True, size=7),
                    handle("This work, HGQ front end", "*", AQUA, size=7)],
           loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), columnspacing=1.4, handletextpad=0.3)
fig.tight_layout(w_pad=1.6)
fig.savefig(OUT / "fig_unsw_pareto.pdf"); plt.close(fig)

# ------------------------------------------------------------------ LeNet-5: the two unrolled convolution kernels
fig, ax = plt.subplots(figsize=(3.45, 2.4))
ax.set_xscale("log")
default = [(11890, 98.70)]
w240 = [(5620, 98.47), (4926, 98.03), (4022, 97.90)]
w1500 = [(5673, 98.66), (4341, 98.46), (3792, 98.32), (2727, 98.02)]
ax.plot(*zip(*sorted(w240)), "-", color=BLUE, lw=0.9, zorder=2)
ax.plot(*zip(*sorted(w1500)), "-", color=AQUA, lw=1.2, zorder=3)
pts(ax, default, "o", GRAY, size=5)
pts(ax, w240, "s", BLUE)
pts(ax, w1500, "*", AQUA, size=9, zorder=5)
lab(ax, "2,727", (2727, 98.02), dx=4, dy=-3, va="top")
lab(ax, "3,792", (3792, 98.32), dx=-4, dy=3, ha="right")
lab(ax, "11,890", (11890, 98.70), dx=-4, dy=-4, ha="right", va="top")
ax.set_xlim(2200, 14000); ax.set_ylim(97.8, 98.85)
ax.set_xticks([3000, 4000, 6000, 8000, 12000]); ax.set_xticklabels(["3k", "4k", "6k", "8k", "12k"]); ax.minorticks_off()
ax.set_xlabel("LUTs of the two convolution kernels"); ax.set_ylabel("Accuracy (%)")
ax.legend(handles=[handle("Uniform cost, 240 epochs", "o", GRAY), handle("Weighted cost, 240 epochs", "s", BLUE),
                   handle("Weighted cost, 1,500 epochs", "*", AQUA, size=7)], loc="lower right", handletextpad=0.3, borderaxespad=0.3)
fig.savefig(OUT / "fig_lenet_conv.pdf"); plt.close(fig)

# ------------------------------------------------------------------ method figure: lane-aligned N:M and short indices
import numpy as np
from matplotlib.patches import Rectangle
LANE = ["#d6e6fa", "#fde3d4", "#d3f1ea", "#ece3f7"]
LANE_DARK = [BLUE, ORANGE, AQUA, "#8e6cc8"]
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 1.75), gridspec_kw=dict(width_ratios=[1.55, 1.0, 1.05]))
rows, cols, S = 4, 16, 4
rng = np.random.default_rng(3)
keep = np.zeros((rows, cols), bool)
for r in range(rows):
    for l in range(S):
        keep[r, l + S * rng.integers(0, cols // S)] = True
vals = rng.choice([-3, -2, -1, 1, 2, 3], size=(rows, cols))
for r in range(rows):
    for col in range(cols):
        l = col % S
        a.add_patch(Rectangle((col, rows - 1 - r), 1, 1, fc=LANE_DARK[l] if keep[r, col] else LANE[l], ec="white", lw=0.8))
        if keep[r, col]:
            a.text(col + 0.5, rows - 0.5 - r, f"{vals[r, col]:+d}", ha="center", va="center", fontsize=5.5, color="white")
for k in range(1, cols // S):
    a.axvline(S * k, color=INK, lw=0.4, ls=(0, (2, 2)))
a.set_xlim(0, cols); a.set_ylim(-0.9, rows + 0.1); a.set_aspect("equal"); a.axis("off")
for l in range(S):
    a.text(l + 0.5, -0.45, f"$l_{l}$", ha="center", va="center", fontsize=6)
a.text(cols / 2, -0.75, "inputs (lane = input mod $S$, $S=4$)", ha="center", va="top", fontsize=6.5)
a.set_title("(a) Lane-aligned 1:4: one weight per group\nof $M=4$ inputs of the same lane", fontsize=7)
# (b) weights per (row, lane) slot: unstructured mask of the same density vs lane-aligned
uns = np.zeros((rows, cols), bool)
uns.flat[rng.choice(rows * cols, size=rows * cols // 4, replace=False)] = True
cnt_u = np.array([[uns[r, l::S].sum() for l in range(S)] for r in range(rows)])
cnt_n = np.array([[keep[r, l::S].sum() for l in range(S)] for r in range(rows)])
for k, (cnt, x0, title) in enumerate(((cnt_u, 0, "unstructured 25%"), (cnt_n, 5.4, "lane-aligned 1:4"))):
    for r in range(rows):
        for l in range(S):
            v = int(cnt[r, l])
            b.add_patch(Rectangle((x0 + l, rows - 1 - r), 1, 1, fc=["#f2f2f2", "#cfe8e1", "#f9c9ad", "#f47230"][min(v, 3)], ec="white", lw=0.8))
            b.text(x0 + l + 0.5, rows - 0.5 - r, str(v), ha="center", va="center", fontsize=6)
    b.text(x0 + 2, rows + 0.25, title, ha="center", va="bottom", fontsize=6)
    b.text(x0 + 2, -0.3, f"{int(cnt.max())} beat{'s' if cnt.max() > 1 else ''}, {int((cnt.max() * rows * S - cnt.sum()))} idle slots",
           ha="center", va="top", fontsize=6)
b.set_xlim(-0.2, 9.6); b.set_ylim(-1.2, rows + 1.0); b.set_aspect("equal"); b.axis("off")
b.set_title("(b) Weights per (row, lane) slot", fontsize=7)
# (c) bits stored per kept weight, 4-bit weights, 1024 inputs, SIMD 8
labels = ["full index", "short index"]
wb, full, short = 4, 7, 2
c.barh([1, 0], [wb, wb], color=BLUE, height=0.55)
c.barh([1, 0], [full, short], left=[wb, wb], color=ORANGE, height=0.55)
c.set_yticks([1, 0]); c.set_yticklabels(labels, fontsize=6.5)
c.text(wb + full + 0.2, 1, f"{wb + full} bits", va="center", fontsize=6)
c.text(wb + short + 0.2, 0, f"{wb + short} bits", va="center", fontsize=6)
c.set_xlim(0, 14.5); c.set_xlabel("bits per kept weight", fontsize=6.5)
from matplotlib.patches import Patch
c.legend(handles=[Patch(fc=BLUE, label="weight"), Patch(fc=ORANGE, label="index")],
         loc="lower right", fontsize=5.8, handletextpad=0.3, borderaxespad=0.1)
c.set_title("(c) Index width, 1:4, 1024 inputs,\nSIMD 8, 4-bit weights", fontsize=7)
c.tick_params(labelsize=6)
fig.tight_layout(w_pad=1.0)
fig.savefig(OUT / "fig_nm.pdf"); plt.close(fig)

# ------------------------------------------------------------------ latency breakdown of an unrolled FINN chain vs the fused graph
fig, ax = plt.subplots(figsize=(3.45, 1.55))
parts = [("FIFOs", GRAY), ("node output queues", "#c7c7c7"), ("threshold nodes", ORANGE), ("arithmetic", BLUE), ("stream interface", AQUA)]
bars = {"A, chain": [16, 8, 18, 10, 0], "A, fused": [0, 0, 0, 5, 2], "B, chain": [16, 8, 30, 12, 0], "B, fused": [0, 0, 0, 9, 2]}
for yi, (name, v) in enumerate(reversed(list(bars.items()))):
    left = 0
    for (pname, col), w in zip(parts, v):
        if w:
            ax.barh(yi, w, left=left, color=col, height=0.6, edgecolor="white", linewidth=0.5)
            left += w
    ax.text(left + 0.8, yi, f"{left}", va="center", fontsize=6.5)
ax.set_yticks(range(len(bars))); ax.set_yticklabels(list(reversed(list(bars))), fontsize=6.5)
ax.set_xlim(0, 75); ax.set_xlabel("Latency (clock cycles)"); ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc=c_, label=n) for n, c_ in parts], loc="lower center", bbox_to_anchor=(0.5, 1.0),
          ncol=3, fontsize=6, handlelength=1.0, handletextpad=0.4, columnspacing=1.0)
fig.savefig(OUT / "fig_fifo.pdf"); plt.close(fig)
print("figures written to", OUT)
