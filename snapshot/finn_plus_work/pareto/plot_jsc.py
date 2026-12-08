"""JSC Pareto figure with the trained and implemented networks of /mnt/data6/finn_plus_work/jsc."""
src = open("/mnt/data6/finn_plus_work/pareto/plots.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ JSC")])
exec(src[src.index("HLS4ML = ["):src.index("fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.0))")])
# hls4ml and da4ml on HGQ-trained models (da4ml paper), kept apart from the older hls4ml results
HGQ_HLS4ML = [(13258, 76.9, 21.6), (7502, 76.6, 14.7), (6690, 76.5, 14.3), (5209, 76.3, 14.0), (3498, 76.0, 13.4), (3043, 75.9, 13.5)]
DA4ML = [(12032, 76.9, 20.0), (6153, 76.6, 19.5), (5613, 76.5, 19.8), (4129, 76.3, 14.8), (2814, 76.0, 14.9), (2485, 75.9, 14.7)]
HGQ = [(6236, 76.4, 30), (3162, 75.9, 20), (1540, 75.0, 20), (565, 73.9, 15), (468, 72.5, 10), (10182, 76.9, 36.3), (5991, 76.6, 26.2), (2298, 75.6, 18.6), (1390, 74.9, 14.5), (366, 73.2, 9.1)]
OLD = [(39782, 74.8, 55), (9149, 72.3, 55), (11193, 71.9, 70), (17577, 74.8, 70), (48321, 74.4, 45), (63251, 76.2, 45)]
# this work, trained on the same data, post-route on xczu7ev at 200 MHz: (LUT, accuracy, ns, cycles)
OURS = [(1737, 74.78, 16.5, 4), (2647, 75.32, 18.3, 4), (3625, 75.79, 18.2, 4), (4998, 75.96, 21.0, 5), (5905, 76.20, 23.9, 5)]
# HGQ trained on this machine (two runs of 3000 epochs), built with the da4ml flow, same device and constraint
LOCAL_HGQ = [(1537, 74.75, 15.9), (2103, 75.05, 18.0), (2580, 75.49, 18.0), (5006, 75.86, 19.3), (5134, 76.00, 20.0), (6786, 76.17, 21.0)]
LOCAL_HGQ_OFF = [(3285, 75.45, 19.1)]  # implemented too, dominated by the 75.49% point
OURS_FAST = [(1858, 74.78, 13.2, 3), (3102, 75.32, 14.8, 3), (5547, 75.96, 18.9, 4), (6648, 76.20, 20.0, 4)]

fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.2))
for ax, yi in ((a, 1), (b, 2)):
    ax.set_xscale("log")
    pts(ax, [(p[0], p[yi]) for p in OLD], "o", GRAY)
    pts(ax, [(p[0], p[yi]) for p in LUTNETS if p[yi]], "^", GRAY)
    pts(ax, [(p[0], p[yi]) for p in FINN], "s", BLUE)
    pts(ax, [(p[0], p[yi]) for p in HGQ + HGQ_HLS4ML + DA4ML], "D", ORANGE, size=6.5)
    pts(ax, [(DRAFT[0], DRAFT[yi])], "s", BLUE, hollow=True, size=8)
    pts(ax, [(p[0], p[yi]) for p in LOCAL_HGQ + LOCAL_HGQ_OFF], "D", ORANGE, hollow=True, size=7.5, zorder=4)
step(a, frontier([(p[0], p[1]) for p in HGQ + HGQ_HLS4ML + DA4ML]), ORANGE, xmax=7e4)
a.plot([p[0] for p in LOCAL_HGQ], [p[1] for p in LOCAL_HGQ], "-", color=ORANGE, lw=1.2, alpha=0.6, zorder=2)
a.plot([p[0] for p in OURS], [p[1] for p in OURS], "-", color=AQUA, lw=1.6, zorder=3)
pts(a, [(p[0], p[1]) for p in OURS], "*", AQUA, size=14, zorder=5)
label(a, "本工作（实测）", (1737, 74.78), dx=6, dy=-12, va="top")
label(a, "da4ml / hls4ml 发表的结果\n（HGQ 训练的模型）", (2485, 75.9), dx=-8, dy=8, ha="right")
label(a, "HGQ，本机训练", (5134, 75.99), dx=10, dy=-10, va="top")
label(a, "hls4ml（QKeras）", (39782, 74.8), dx=0, dy=-9, ha="center", va="top")
label(a, "hls4ml（Fahim 等）", (63251, 76.2), dx=-6, dy=7, ha="right")
label(a, "FINN 稠密", (57893, 73.78), dx=0, dy=-9, ha="center", va="top")
label(a, "雏形", DRAFT[:2], dx=7, dy=-3, va="center")
label(a, "FINNAS", (6806, 74.36), dx=6, dy=-8, va="top")
a.set_xlim(250, 1e5); a.set_ylim(72, 77.3)
a.set_xlabel("LUT（对数）　← 越少越好"); a.set_ylabel("精度（%）　越高越好 →"); a.set_title("JSC：精度—LUT")
b.set_yscale("log")
pts(b, [(p[0], p[2]) for p in OURS + OURS_FAST], "*", AQUA, size=14, zorder=5)
label(b, "本工作（实测），13–24 ns", (1737, 16.5), dx=-4, dy=30, ha="center")
label(b, "da4ml / hls4ml，HGQ 训练的模型", (366, 9.1), dx=10, dy=-12, va="top")
label(b, "hls4ml（QKeras）", (39782, 55), dx=8, dy=-12, ha="left", va="top")
label(b, "FINN 稠密", (57893, 110), dx=-4, dy=9, ha="center")
label(b, "雏形", DRAFT[::2], dx=-8, dy=4, ha="right")
label(b, "TreeLUT", (796, 1.1), dx=7, dy=-2, va="center")
b.set_xlim(250, 1e5); b.set_ylim(0.8, 200)
b.set_xlabel("LUT（对数）　← 越少越好"); b.set_ylabel("延迟（ns，对数）　← 越短越好"); b.set_title("JSC：延迟—LUT")
fig.legend(handles=handles([
    ("hls4ml（QKeras、Fahim 等）", "o", GRAY, False), ("LUT 网络和树模型", "^", GRAY, False),
    ("FINN、FINNAS", "s", BLUE, False), ("雏形", "s", BLUE, True), ("HGQ 训练的模型，发表的结果（hls4ml 或 da4ml 生成）", "D", ORANGE, False),
    ("HGQ，本机训练，da4ml 的流程", "D", ORANGE, True),
    ("本工作：训练并实现的网络", "*", AQUA, False)]),
    loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handletextpad=0.4)
note(fig, "星形和空心菱形都在同一份公开数据（OpenML 42468，hls4ml 教程的划分）上本机训练，xczu7ev 上 200 MHz 约束布局布线，RTL 仿真逐位一致。延迟含输入寄存器。发表的结果来自各自论文，器件不同。")
fig.tight_layout(rect=(0, 0.035, 1, 0.9))
fig.savefig(f"{OUT}/pareto_jsc.png"); plt.close(fig)

# ------------------------------------------------------------------ parity with HGQ, same flow
import math
OURS4 = [(1737, 74.78), (2647, 75.32), (3625, 75.79), (5547, 75.96), (6648, 76.20)]   # 4 cycles, like the HGQ builds
PUB = [(2485, 75.9), (2814, 76.0), (4129, 76.3), (5613, 76.5), (6153, 76.6)]          # da4ml RTL, 200 MHz, published
fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw=dict(width_ratios=[1.45, 1]))
a.set_xscale("log")
hg = sorted(LOCAL_HGQ)
a.plot([p[0] for p in hg], [p[1] for p in hg], "-", color=ORANGE, lw=1.4, zorder=2)
pts(a, [(p[0], p[1]) for p in LOCAL_HGQ + LOCAL_HGQ_OFF], "D", ORANGE, hollow=True, size=8, zorder=4)
a.plot([p[0] for p in OURS4], [p[1] for p in OURS4], "-", color=AQUA, lw=1.8, zorder=3)
pts(a, OURS4, "*", AQUA, size=15, zorder=5)
pts(a, PUB, "D", ORANGE, size=7, zorder=3)
for (x, y), (dx, dy, ha, va) in zip(OURS4, [(8, -4, "left", "top"), (8, -5, "left", "top"), (-9, 3, "right", "bottom"), (9, -6, "left", "top"), (-8, 7, "right", "bottom")]):
    label(a, f"{y:.2f}%，{x:,}", (x, y), dx=dx, dy=dy, ha=ha, va=va)
label(a, "da4ml 论文发表的结果\n（训练配方没有复现出来）", (2814, 76.0), dx=-10, dy=10, ha="right")
label(a, "HGQ，本机训练", (2103, 75.05), dx=-9, dy=4, ha="right")
a.set_xlim(1300, 8500); a.set_ylim(74.55, 76.75)
a.set_xticks([1500, 2000, 3000, 4000, 5000, 7000]); a.set_xticklabels(["1,500", "2,000", "3,000", "4,000", "5,000", "7,000"])
a.minorticks_off()
a.set_xlabel("LUT（对数）　← 越少越好"); a.set_ylabel("精度（%）　越高越好 →"); a.set_title("同一份数据、同一器件、同一约束：精度—LUT")

def at(curve, acc):
    for (l0, a0, *_), (l1, a1, *_) in zip(curve, curve[1:]):
        if a0 <= acc <= a1:
            return math.exp(math.log(l0) + (acc - a0) / (a1 - a0) * (math.log(l1) - math.log(l0)))
    return None
rows = []
for lut, acc in OURS4:
    h = at(hg, acc)
    rows.append((acc, lut / h if h else lut / hg[-1][0], h is None))
ys = list(range(len(rows)))[::-1]
b.axvline(1.0, color="#9a9a9a", lw=1.0, zorder=1)
for y, (acc, r, edge) in zip(ys, rows):
    b.plot([1.0, r], [y, y], "-", color=AQUA, lw=2.2, zorder=2, solid_capstyle="round")
    if edge:
        b.plot([r], [y], "o", ms=9, mfc="white", mec=AQUA, mew=1.8, zorder=3)
    else:
        b.plot([r], [y], "o", ms=9, color=AQUA, zorder=3, **RING)
    b.annotate(f"{r:.2f}" + ("（对 76.17% 的点）" if edge else ""), (r, y), xytext=(9 if r >= 1 else -9, 0), textcoords="offset points",
               ha="left" if r >= 1 else "right", va="center", fontsize=8.6, color=INK)
b.set_yticks(ys); b.set_yticklabels([f"{acc:.2f}%" for acc, _, _ in rows])
b.set_xlim(0.7, 1.3); b.set_ylim(-0.6, len(rows) - 0.4)
b.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2]); b.grid(axis="y", visible=False)
b.set_xlabel("本工作的 LUT ÷ 本机 HGQ 在同一精度下的 LUT　（小于 1：本工作更省）"); b.set_ylabel("本工作的网络（测试精度）")
b.set_title("同精度下的 LUT 之比：0.82–1.11")
fig.legend(handles=handles([
    ("本工作：定点训练加剪枝，融合成一张加法图", "*", AQUA, False),
    ("HGQ，本机训练，da4ml 的流程", "D", ORANGE, True),
    ("HGQ 训练的模型，da4ml 论文发表的结果（200 MHz 目标）", "D", ORANGE, False)]),
    loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.8, handletextpad=0.4)
note(fig, "全部是 xczu7ev 上 200 MHz 约束的布局布线结果，4 个周期（含输入寄存器），RTL 仿真与整数网络逐位一致。HGQ 76.17% 的点只到 190 MHz。右图的 HGQ 取值是它相邻两个点之间按对数 LUT 内插。发表的结果器件不同。")
fig.tight_layout(rect=(0, 0.04, 1, 0.92))
fig.savefig(f"{OUT}/pareto_jsc_parity.png"); plt.close(fig)
print("ok")
