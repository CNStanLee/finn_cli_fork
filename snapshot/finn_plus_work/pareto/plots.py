"""Pareto figures for the experiment plan. Literature and draft numbers are those of the tables in
dev_notes/experiment_plan.md; the N:M curves come from nm_network.json (flow estimates)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

OUT = "/mnt/data6/prj/finn_cli_fork/dev_notes/export/fig"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(FONT)
plt.rcParams.update({
    "font.family": fm.FontProperties(fname=FONT).get_name(), "font.size": 9, "axes.unicode_minus": False,
    "text.color": "#191919", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.edgecolor": "#c9c9c9", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ebebeb", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 200, "figure.dpi": 100,
})
BLUE, ORANGE, AQUA, GRAY, INK, SUB = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
RING = dict(markeredgecolor="white", markeredgewidth=1.3)


def pts(ax, data, marker, color, size=7.5, hollow=False, zorder=3, **kw):
    x, y = zip(*data)
    if hollow:
        ax.plot(x, y, marker, ms=size, mfc="white", mec=color, mew=1.7, ls="none", zorder=zorder, **kw)
    else:
        ax.plot(x, y, marker, ms=size, color=color, ls="none", zorder=zorder, **RING, **kw)


def frontier(points, better_y="high"):
    """Non-dominated points for smaller x and (higher|lower) y, as a step line."""
    best, out = None, []
    for x, y in sorted(points, key=lambda p: (p[0], -p[1] if better_y == "high" else p[1])):
        if best is None or (y > best if better_y == "high" else y < best):
            out.append((x, y)); best = y
    return out


def step(ax, front, color, better_y="high", xmax=None):
    xs, ys = [], []
    for i, (x, y) in enumerate(front):
        if i:
            xs.append(x); ys.append(front[i - 1][1])
        xs.append(x); ys.append(y)
    if xmax:
        xs.append(xmax); ys.append(front[-1][1])
    ax.plot(xs, ys, color=color, lw=1.2, alpha=0.75, zorder=2)


def label(ax, text, xy, dx=6, dy=6, ha="left", va="bottom", color=INK, size=8.2):
    ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size, color=color, zorder=6)


def arrow(ax, a, b, color=AQUA):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=7, shrinkB=7), zorder=4)


def handles(items):
    out = []
    for text, marker, color, hollow in items:
        if marker == "-":
            out.append(Line2D([], [], color=color, lw=1.4, label=text))
        elif hollow:
            out.append(Line2D([], [], marker=marker, ls="none", ms=13 if marker == "*" else 8, mfc="white", mec=color, mew=1.7, label=text))
        else:
            out.append(Line2D([], [], marker=marker, ls="none", ms=14 if marker == "*" else 8, color=color, label=text, **RING))
    return out


def note(fig, text):
    fig.text(0.008, 0.008, text, fontsize=7.6, color=SUB, ha="left", va="bottom")


# ------------------------------------------------------------------ JSC
HLS4ML = [  # (LUT, accuracy %, latency ns)
    (39782, 74.8, 55), (9149, 72.3, 55), (11193, 71.9, 70), (17577, 74.8, 70), (48321, 74.4, 45), (63251, 76.2, 45),
    (6236, 76.4, 30), (3162, 75.9, 20), (1540, 75.0, 20), (565, 73.9, 15), (468, 72.5, 10),
    (10182, 76.9, 36.3), (5991, 76.6, 26.2), (2298, 75.6, 18.6), (1390, 74.9, 14.5), (366, 73.2, 9.1),
    (12032, 76.9, 20.0), (4129, 76.3, 14.8), (2485, 75.9, 14.7), (12298, 76.9, 34.0), (4655, 76.3, 20.8), (2734, 75.9, 19.0),
]
LUTNETS = [
    (14428, 70.6, None), (37931, 71.8, 13), (12436, 72, 5), (236541, 75, 21), (36484, 75.0, 15.9), (4684, 72, 3),
    (92357, 75.0, 13.6), (8535, 75.0, 7), (1243, 72.9, 5), (42742, 74.4, 9.6), (2786, 72.5, None), (58409, 74.9, None),
    (110, 74.0, 1.5), (720, 75.6, 3.6), (4972, 76.3, 7.3), (2234, 75.6, 2.7), (796, 74.6, 1.1),
]
FINN = [(57893, 73.78, 110), (46735, 73.72, 105), (37386, 73.63, 95), (10102, 73.25, 59), (21409, 75.03, 71.1), (8125, 74.54, 66.0), (6806, 74.36, 62.2)]
DRAFT = (3784, 73.6, 43)
OURS_A = [(1959, 20.5), (1767, 20.4), (2262, 22.6), (1778, 20.4)]
OURS_B = [(7458, 36.1), (7640, 40.2), (10096, 50.4), (6339, 34.7)]
CHAIN_A, CHAIN_B = (3925, 205), (9738, 222)

fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.0))
a.set_xscale("log")
pts(a, [(p[0], p[1]) for p in HLS4ML], "o", GRAY)
pts(a, [(p[0], p[1]) for p in LUTNETS], "^", GRAY)
pts(a, [(p[0], p[1]) for p in FINN], "s", BLUE)
step(a, frontier([(p[0], p[1]) for p in HLS4ML + LUTNETS]), GRAY, xmax=3e5)
step(a, frontier([(p[0], p[1]) for p in FINN]), BLUE, xmax=3e5)
pts(a, [DRAFT[:2]], "D", ORANGE, size=8.5, zorder=5)
a.plot([1700, 3000], [73.6, 73.6], color=AQUA, lw=5, solid_capstyle="round", zorder=4)
pts(a, [(2260, 73.6)], "*", AQUA, size=15, hollow=True, zorder=5)
label(a, "本工作（预期）", (1700, 73.6), dx=-9, dy=0, ha="right", va="center")
label(a, "雏形", DRAFT[:2], dx=7, dy=-3, va="center")
label(a, "FINN 稠密", (57893, 73.78), dx=6, dy=-4, va="top")
label(a, "FINNAS", (6806, 74.36), dx=6, dy=-2, va="top")
label(a, "HGQ", (366, 73.2), dx=-6, dy=0, ha="right", va="center")
label(a, "DWN", (110, 74.0), dx=6, dy=2)
label(a, "da4ml RTL", (2485, 75.9), dx=-5, dy=6, ha="right")
a.set_xlim(80, 3e5); a.set_ylim(70, 77.5)
a.set_xlabel("LUT（对数）　← 越少越好"); a.set_ylabel("精度（%）　越高越好 →")
a.set_title("JSC：精度—LUT")

b.set_xscale("log"); b.set_yscale("log")
pts(b, [(p[0], p[2]) for p in HLS4ML], "o", GRAY)
pts(b, [(p[0], p[2]) for p in LUTNETS if p[2]], "^", GRAY)
pts(b, [(p[0], p[2]) for p in FINN], "s", BLUE)
pts(b, [CHAIN_A, CHAIN_B], "s", BLUE, hollow=True)
pts(b, [DRAFT[::2]], "D", ORANGE, size=8.5, zorder=5)
pts(b, OURS_A + OURS_B, "*", AQUA, size=13, zorder=5)
arrow(b, CHAIN_A, (1860, 21.5)); arrow(b, CHAIN_B, (7300, 38))
label(b, "FINN+ 链路（同一网络，带 FIFO）", CHAIN_B, dx=9, dy=5, va="bottom")
label(b, "本工作：融合原型\n网络 A（2 bit 激活）", (1767, 20.4), dx=-16, dy=22, ha="right", va="bottom")
b.annotate("网络 B（4 bit 激活）", (7900, 38), xytext=(21000, 27.5), fontsize=8.2, color=INK, va="center", ha="left", zorder=6,
           arrowprops=dict(arrowstyle="-", color=SUB, lw=0.7, shrinkA=2, shrinkB=6))
label(b, "雏形", DRAFT[::2], dx=5, dy=-9, ha="left", va="top")
label(b, "FINN 稠密", (57893, 110), dx=4, dy=-8, ha="center", va="top")
label(b, "da4ml RTL", (2485, 14.7), dx=-2, dy=-9, ha="center", va="top")
label(b, "TreeLUT", (796, 1.1), dx=7, dy=-2, va="center")
b.set_xlim(80, 3e5); b.set_ylim(0.8, 320)
b.set_xlabel("LUT（对数）　← 越少越好"); b.set_ylabel("延迟（ns，对数）　← 越短越好")
b.set_title("JSC：延迟—LUT")
fig.legend(handles=handles([
    ("hls4ml 一族（QKeras、HGQ、da4ml）", "o", GRAY, False), ("LUT 网络和树模型", "^", GRAY, False),
    ("FINN 一族（FINN、FINNAS）", "s", BLUE, False), ("FINN+ 链路（本机实测）", "s", BLUE, True), ("雏形", "D", ORANGE, False),
    ("本工作：原型实测", "*", AQUA, False), ("本工作：预期", "*", AQUA, True), ("各组的前沿", "-", GRAY, False)]),
    loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handletextpad=0.4)
note(fig, "既有工作和雏形是各自论文报告的布局布线结果（器件不同）。本工作的星形是 xczu7ev 上的原型，权重随机，所以右图没有精度；左图的预期（1.7–3.0 千 LUT）按雏形的模型（73.6%）推算。")
fig.tight_layout(rect=(0, 0.035, 1, 0.9))
fig.savefig(f"{OUT}/pareto_jsc.png"); plt.close(fig)

# ------------------------------------------------------------------ UNSW-NB15
fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.0))
a.set_xscale("log"); a.set_yscale("log")
other = [(15949, 10.5, "LogicNets"), (3336, 9, "PolyLUT"), (345, 1.5, "TreeLUT"), (89, 1.0, None), (17990, 18, "二值全展开"), (6943, 113, "q-InfoNEAT")]
pts(a, [(o[0], o[1]) for o in other], "o", GRAY)
pts(a, [(16131, 60)], "s", BLUE)
pts(a, [(4298, 65)], "D", ORANGE, size=8.5, zorder=5)
ours = [(4372, 34.2), (5280, 30.3), (5631, 40.3)]
pts(a, ours, "*", AQUA, size=13, zorder=5)
arrow(a, (4298, 65), (4500, 37))
for x, y, t in other:
    if t:
        label(a, t, (x, y), dx=7, dy=-2, va="center")
label(a, "FINN 稠密，全展开", (16131, 60), dx=7, dy=4)
label(a, "雏形", (4298, 65), dx=-8, dy=3, ha="right")
label(a, "本工作：融合原型\n30–40 ns", (4372, 34.2), dx=-9, dy=-4, ha="right", va="top")
a.set_xlim(60, 6e4); a.set_ylim(0.7, 200)
a.set_xlabel("LUT（对数）　← 越少越好"); a.set_ylabel("延迟（ns，对数）　← 越短越好")
a.set_title("UNSW-NB15：延迟—LUT（最高吞吐）")

b.set_xscale("log"); b.set_yscale("log")
finn_t1 = [(10317.62, 2183), (106728, 1529), (1105632.72, 3049), (132013857.42, 13265), (518476433.79, 16131)]
draft_t1 = [(14855.49, 2028), (98829.85, 1577), (1132246.38, 2839), (134048257.37, 4183), (521376433.79, 4298)]
b.plot(*zip(*finn_t1), "-", color=BLUE, lw=1.8, zorder=2); pts(b, finn_t1, "s", BLUE)
b.plot(*zip(*draft_t1), "-", color=ORANGE, lw=1.8, zorder=2); pts(b, draft_t1, "D", ORANGE)
dense_here = [(1.0e6, 5305), (5.0e6, 16781)]
pts(b, dense_here, "s", BLUE, hollow=True)
ours_t = [(1.0e6, 2711), (5.0e6, 9100), (2.92e8, 4372), (3.63e8, 5280), (5.46e8, 5631)]
pts(b, ours_t, "*", AQUA, size=13, zorder=5)
arrow(b, (1.0e6, 5305), (1.0e6, 2950)); arrow(b, (5.0e6, 16781), (5.0e6, 9900))
label(b, "折叠稀疏：LUT −49%", (1.0e6, 2711), dx=10, dy=-9, ha="left", va="top")
label(b, "全展开 DA 链路：\nLUT −46%", (5.0e6, 9100), dx=-10, dy=0, ha="right", va="center")
label(b, "融合原型", (3.63e8, 5280), dx=0, dy=9, ha="center")
label(b, "FINN（雏形表 I）", (132013857.42, 13265), dx=-8, dy=6, ha="right")
label(b, "雏形", (134048257.37, 4183), dx=-4, dy=-9, ha="right", va="top")
b.set_xlim(5e3, 1.5e9); b.set_ylim(1000, 30000)
b.set_xlabel("吞吐（FPS，对数）　越高越好 →"); b.set_ylabel("LUT（对数）　← 越少越好")
b.set_title("UNSW-NB15：LUT—吞吐")
fig.legend(handles=handles([
    ("其他既有工作", "o", GRAY, False), ("FINN 稠密（雏形表 I）", "s", BLUE, False), ("FINN+ 稠密（本机实测）", "s", BLUE, True),
    ("雏形", "D", ORANGE, False), ("本工作：实测", "*", AQUA, False)]),
    loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.8, handletextpad=0.4)
note(fig, "本工作的点都是 xczu7ev 上的布局布线结果，网络是 FINN 公开的预训练模型（约 91.9%）；雏形是自己的 90% 稀疏模型（91.63%）。右图只画了 LUT：100 万 FPS 的两个点另有 22 和 16 个 RAMB18。")
fig.tight_layout(rect=(0, 0.035, 1, 0.92))
fig.savefig(f"{OUT}/pareto_unsw.png"); plt.close(fig)

# ------------------------------------------------------------------ LeNet-5 and MobileNet-V1
fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.0))
a.set_xscale("log"); a.set_yscale("log")
pts(a, [(35644, 995), (44000, 6816)], "o", GRAY)
pts(a, [(13649, 92015)], "D", ORANGE, size=8.5)
a.fill_between([7000, 10000], 190000, 240000, color=AQUA, alpha=0.25, lw=0, zorder=2)
pts(a, [(8400, 213000)], "*", AQUA, size=15, hollow=True, zorder=5)
label(a, "Rama 等", (35644, 995), dx=7, dy=0, va="center"); label(a, "FPGA-QNN", (44000, 6816), dx=7, dy=0, va="center")
label(a, "雏形（PYNQ-Z2，100 MHz）", (13649, 92015), dx=8, dy=-2, va="center")
label(a, "本工作（预期，ZCU104）\n7–10 千 LUT，另加 4–8 个 RAMB18", (8400, 213000), dx=10, dy=4)
a.set_xlim(3000, 1e5); a.set_ylim(500, 6e5)
a.set_xlabel("LUT（对数）　← 越少越好"); a.set_ylabel("吞吐（FPS，对数）　越高越好 →")
a.set_title("LeNet-5：吞吐—LUT")

b.set_yscale("log")
mob = [(161944, 809.8, "FPL'19"), (173522, 332.6, "Light-OPU"), (308449, 302.3, "FPL'21"), (145049, 549.3, "Mixed & Match"),
       (180100, 537.9, "FILM-QNN"), (308449, 267.8, None), (529242, 1627, "LUTMUL")]
pts(b, [(m[0] / 1e3, m[1]) for m in mob], "o", GRAY)
pts(b, [(501.363, 925)], "s", BLUE)
pts(b, [(380.477, 2245.4)], "D", ORANGE, size=8.5)
b.plot([300, 380], [2200, 2200], color=AQUA, lw=5, solid_capstyle="round", zorder=4)
pts(b, [(340, 2200)], "*", AQUA, size=15, hollow=True, zorder=5)
for x, y, t in mob:
    if t == "Mixed & Match":
        label(b, t, (x / 1e3, y), dx=0, dy=7, ha="center", size=7.8)
    elif t:
        label(b, t, (x / 1e3, y), dx=7, dy=-1, va="center", size=7.8)
label(b, "FINN（第三方重跑）", (501.363, 925), dx=-2, dy=-9, ha="center", va="top")
label(b, "雏形", (380.477, 2245.4), dx=8, dy=3)
label(b, "本工作（预期）\n与雏形持平到少 20%", (340, 2200), dx=-6, dy=10, ha="right")
b.set_xlim(100, 600); b.set_ylim(200, 4000)
b.set_xlabel("LUT（千）　← 越少越好"); b.set_ylabel("吞吐（FPS，对数）　越高越好 →")
b.set_title("MobileNet-V1：吞吐—LUT")
fig.legend(handles=handles([("其他既有工作", "o", GRAY, False), ("FINN", "s", BLUE, False), ("雏形", "D", ORANGE, False), ("本工作：预期", "*", AQUA, True)]),
           loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=1.8, handletextpad=0.4)
note(fig, "两张图里本工作都只有预期，没有构建。MobileNet-V1 的既有工作不报告块 RAM 和 DSP，而 N:M 的收益主要在这两项上，见下一张图。")
fig.tight_layout(rect=(0, 0.035, 1, 0.92))
fig.savefig(f"{OUT}/pareto_lenet_mobilenet.png"); plt.close(fig)

# ------------------------------------------------------------------ dense against N:M, by throughput (flow estimates)
R = json.load(open("/mnt/data6/finn_plus_work/pareto/nm_network.json"))


def series(key):
    rows = {}
    for d, v in R.items():
        b = d.rstrip("/").split("/")
        name = b[-1].split("@")[0] if "@" in b[-1] else (b[-2] if b[-1] == "dense" else b[-1])
        if name.split("-w")[0] == key or name == key:
            rows[round(v["fps"])] = v
    return [rows[k] for k in sorted(rows)]


def compact(v):
    return f"{v / 1000:.0f}K" if v >= 10000 else f"{v / 1000:.1f}K".replace(".0K", "K") if v >= 1000 else f"{v:.0f}"


def curves(nets, fname, caps, notes, figsize):
    fig, axes = plt.subplots(len(nets), 3, figsize=figsize, squeeze=False)
    for r, (key, title) in enumerate(nets):
        s = series(key)
        fps = [v["fps"] for v in s]
        for c, (res, name, scale) in enumerate((("LUT", "LUT（千）", 1e3), ("B18", "RAMB18（个）", 1), ("DSP", "DSP（个）", 1))):
            ax = axes[r][c]
            top = max(v["variants"]["稠密"][res] for v in s) / scale
            if res == "DSP" and top < 50:  # nothing to show: a handful of DSPs, the same in every variant
                ax.axis("off")
                ax.text(0.5, 0.5, f"DSP：不到 {int(top) + 1} 个，三种实现相同", transform=ax.transAxes, ha="center", va="center", fontsize=9, color=SUB)
                continue
            ax.set_xscale("log")
            for vname, color, hollow, marker in (("稠密", BLUE, False, "s"), ("1:4 现有内核", AQUA, False, "*"), ("1:4 短索引", AQUA, True, "*")):
                y = [v["variants"][vname][res] / scale for v in s]
                ax.plot(fps, y, "-", color=color, lw=1.8, zorder=2, alpha=1.0 if not hollow else 0.6)
                pts(ax, list(zip(fps, y)), marker, color, size=11 if marker == "*" else 6.5, hollow=hollow, zorder=4 if not hollow else 3)
            for cap, text in caps.get(key, {}).get(res, []):
                if cap / scale < top * 1.6:
                    ax.axhline(cap / scale, color=SUB, lw=0.9, zorder=1)
                    ax.text(fps[0] / 1.2, cap / scale, " " + text, fontsize=7.6, color=SUB, va="bottom", ha="left")
                    top = max(top, cap / scale)
            ax.set_ylim(0, top * 1.13)
            ax.set_xlim(fps[0] / 1.25, fps[-1] * 2.1)
            ax.set_xticks(fps); ax.set_xticklabels([compact(f) for f in fps]); ax.minorticks_off()
            d, n = s[-1]["variants"]["稠密"][res], s[-1]["variants"]["1:4 短索引"][res]
            if d > 0 and abs(n / d - 1) >= 0.03:
                ax.annotate(f"{n / d - 1:+.0%}".replace("-", "−"), (fps[-1], n / scale), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=9, color=INK, fontweight="bold")
            ax.set_ylabel(name)
            if r == len(nets) - 1:
                ax.set_xlabel("吞吐目标（FPS，对数）")
            if c == 0:
                ax.set_title(title)
    fig.legend(handles=handles([("稠密（FINN+ 原样）", "s", BLUE, False), ("通道向 1:4，现有稀疏内核", "*", AQUA, False), ("通道向 1:4，短索引（待实现）", "*", AQUA, True)]),
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=2.0, handletextpad=0.4)
    note(fig, notes)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95 if len(nets) > 2 else 0.93))
    fig.savefig(f"{OUT}/{fname}"); plt.close(fig)


ZCU = {"B18": [(624, "ZCU104 的 RAMB18")], "DSP": [(1728, "ZCU104 的 DSP")]}
curves([("mobilenetv1", "MobileNet-V1（W4A4）"), ("resnet18", "ResNet-18（W3A3，CIFAR-100）")], "pareto_cnn_nm.png",
       {"resnet18": {"B18": [(624, "ZCU104 的 RAMB18"), (2160, "加上 URAM（折成 RAMB18）")]}},
       "全部是综合前的估计，越低越好。稠密来自 FINN+ 流程的估计报告；稀疏是把每个矩阵层按单层 N:M 实验里的“稀疏 ÷ 稠密”比例换算。百分数是最高吞吐点上短索引相对稠密的变化。精度没有评估。",
       (12.4, 6.6))
curves([("transformer-radioml", "Transformer：RadioML（W4）"), ("transformer-vision", "Transformer：视觉，CIFAR-10（W4）"), ("transformer-language", "Transformer：语言，TinyStories（W4）")],
       "pareto_transformer_nm.png", {k: ZCU for k in ("transformer-radioml", "transformer-vision", "transformer-language")},
       "全部是综合前的估计，越低越好。流程对注意力算子没有资源估计，三条线都不含它。稀疏内核用 LUT 做乘法，所以换过去的层不再占 DSP。百分数是最高吞吐点上短索引相对稠密的变化。精度没有评估。",
       (12.4, 9.4))
print("figures written to", OUT)
