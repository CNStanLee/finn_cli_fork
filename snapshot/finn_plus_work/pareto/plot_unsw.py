"""UNSW-NB15 Pareto figures with the HGQ front end (run after plots.py, whose UNSW figure this replaces)."""
src = open("/mnt/data6/finn_plus_work/pareto/plots.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ JSC")])
# (LUT, accuracy %, latency ns, label)
OTHER = [(15949, 91.30, 10.5, "LogicNets"), (25050, 88.68, None, None), (3336, 92.0, 9, "PolyLUT"), (345, 92.7, 1.5, "TreeLUT"),
         (89, 91.5, 1.0, None), (17990, 92.0, 18, "二值全展开"), (6943, 94.70, 113, "q-InfoNEAT")]
DRAFT = (4298, 91.63, 65)
FINN_DENSE = (16131, None, 60)
PRE = [(4372, 91.89, 34.2), (5280, 91.89, 30.3), (5631, 91.89, 40.3)]          # FINN's pretrained network, fused (this work, earlier)
# HGQ front end, four trainings (three seeds of 64-64-64 and one 32-32-32), 200 MHz constraint, 4 cycles
HGQ = [(329, 90.60, 12.2), (361, 90.76, 17.0), (608, 91.25, 14.7)]            # not dominated in accuracy against LUTs
HGQ_DOM = [(391, 90.69, 12.9), (454, 90.41, 12.8), (669, 91.08, 16.8), (708, 90.62, 16.5), (710, 90.56, 15.4), (905, 91.05, 17.0),
           (1127, 90.91, 17.1), (1190, 90.41, 17.4), (1252, 91.01, 17.5), (1501, 90.55, 17.6), (1967, 90.62, 16.8), (334, 87.95, 11.9), (473, 89.33, 17.0)]
HGQ_FAST = [(353, 90.60, 13.9), (635, 91.25, 17.4), (712, 90.62, 16.4), (1377, 91.01, 16.9)]   # 2 ns target, 9 cycles

fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.0))
a.set_xscale("log")
pts(a, [(o[0], o[1]) for o in OTHER], "o", GRAY)
pts(a, [DRAFT[:2]], "D", ORANGE, size=8.5, zorder=5)
pts(a, [p[:2] for p in PRE], "*", AQUA, size=12, hollow=True, zorder=4)
front = sorted(HGQ)
a.plot([p[0] for p in front], [p[1] for p in front], "-", color=AQUA, lw=1.6, zorder=3)
pts(a, [p[:2] for p in HGQ_DOM], "*", AQUA, size=10, zorder=4, alpha=0.55)
pts(a, [p[:2] for p in HGQ], "*", AQUA, size=15, zorder=5)
arrow(a, DRAFT[:2], (680, 91.27))
for x, y, _, t in OTHER:
    if t == "PolyLUT":
        label(a, t, (x, y), dx=-8, dy=-2, ha="right", va="center")
    elif t:
        label(a, t, (x, y), dx=7, dy=-2, va="center")
label(a, "雏形\n91.63%，4,298", DRAFT[:2], dx=2, dy=-9, ha="center", va="top")
label(a, "预训练模型融合，91.89%", (5280, 91.89), dx=0, dy=10, ha="center")
label(a, "本工作，HGQ 前端\n91.25%，608 LUT", (608, 91.25), dx=-9, dy=5, ha="right")
label(a, "90.60%，329 LUT", (329, 90.60), dx=-8, dy=-2, ha="right", va="center")
a.set_xlim(60, 6e4); a.set_ylim(87.4, 95.2)
a.set_xlabel("LUT（对数）　← 越少越好"); a.set_ylabel("测试精度（%）　越高越好 →"); a.set_title("UNSW-NB15：精度—LUT")

b.set_xscale("log"); b.set_yscale("log")
pts(b, [(o[0], o[2]) for o in OTHER if o[2]], "o", GRAY)
pts(b, [(FINN_DENSE[0], FINN_DENSE[2])], "s", BLUE)
pts(b, [(DRAFT[0], DRAFT[2])], "D", ORANGE, size=8.5, zorder=5)
pts(b, [(p[0], p[2]) for p in PRE], "*", AQUA, size=12, hollow=True, zorder=4)
pts(b, [(p[0], p[2]) for p in HGQ_DOM if p[1] > 90], "*", AQUA, size=10, zorder=4, alpha=0.55)
pts(b, [(p[0], p[2]) for p in HGQ + HGQ_FAST], "*", AQUA, size=14, zorder=5)
arrow(b, (DRAFT[0], DRAFT[2]), (1500, 19.5))
for x, _, y, t in OTHER:
    if t and y:
        label(b, t, (x, y), dx=7, dy=-2, va="center")
label(b, "FINN 稠密，全展开", (16131, 60), dx=7, dy=4)
label(b, "雏形，65 ns", (4298, 65), dx=-8, dy=3, ha="right")
label(b, "预训练模型融合\n30–40 ns", (5631, 40.3), dx=8, dy=-2, va="center")
label(b, "本工作，HGQ 前端\n12–18 ns", (329, 12.2), dx=0, dy=-10, ha="center", va="top")
b.set_xlim(60, 6e4); b.set_ylim(0.7, 200)
b.set_xlabel("LUT（对数）　← 越少越好"); b.set_ylabel("延迟（ns，对数）　← 越短越好"); b.set_title("UNSW-NB15：延迟—LUT（最高吞吐）")
fig.legend(handles=handles([
    ("其他既有工作（LUT 网络、树模型等）", "o", GRAY, False), ("FINN 稠密（雏形表 I）", "s", BLUE, False), ("雏形", "D", ORANGE, False),
    ("本工作：FINN 预训练模型，融合", "*", AQUA, True), ("本工作：HGQ 前端，融合", "*", AQUA, False)]),
    loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handletextpad=0.4)
note(fig, "星形都是 xczu7ev 上的布局布线结果，RTL 仿真与模型逐位一致。HGQ 前端：四次训练（三个种子和一个更窄的网络）的 16 个检查点，类别均衡的损失，从验证集的前沿上取；大星是其中不被支配的 3 个。FINN 稠密没有报告精度。")
fig.tight_layout(rect=(0, 0.035, 1, 0.92))
fig.savefig(f"{OUT}/pareto_unsw.png"); plt.close(fig)

# ------------------------------------------------------------------ LUT against throughput (folded targets), as before
fig, b = plt.subplots(1, 1, figsize=(7.4, 5.0))
b.set_xscale("log"); b.set_yscale("log")
finn_t1 = [(10317.62, 2183), (106728, 1529), (1105632.72, 3049), (132013857.42, 13265), (518476433.79, 16131)]
draft_t1 = [(14855.49, 2028), (98829.85, 1577), (1132246.38, 2839), (134048257.37, 4183), (521376433.79, 4298)]
b.plot(*zip(*finn_t1), "-", color=BLUE, lw=1.8, zorder=2); pts(b, finn_t1, "s", BLUE)
b.plot(*zip(*draft_t1), "-", color=ORANGE, lw=1.8, zorder=2); pts(b, draft_t1, "D", ORANGE)
dense_here = [(1.0e6, 5305), (5.0e6, 16781)]
pts(b, dense_here, "s", BLUE, hollow=True)
pts(b, [(1.0e6, 2711), (5.0e6, 9100)] + [(2.92e8, 4372), (3.63e8, 5280), (5.46e8, 5631)], "*", AQUA, size=12, hollow=True, zorder=4)
pts(b, [(3.29e8, 329), (2.35e8, 361), (2.71e8, 608), (6.50e8, 353), (5.17e8, 635), (5.48e8, 712), (5.33e8, 1377)], "*", AQUA, size=14, zorder=5)
arrow(b, (1.0e6, 5305), (1.0e6, 2950)); arrow(b, (5.0e6, 16781), (5.0e6, 9900))
label(b, "折叠稀疏：LUT −49%", (1.0e6, 2711), dx=10, dy=-9, ha="left", va="top")
label(b, "全展开 DA 链路：\nLUT −46%", (5.0e6, 9100), dx=-10, dy=0, ha="right", va="center")
label(b, "预训练模型融合", (3.63e8, 5280), dx=0, dy=9, ha="center")
label(b, "HGQ 前端\n0.33–1.4 千 LUT", (2.35e8, 361), dx=-10, dy=0, ha="right", va="center")
label(b, "FINN（雏形表 I）", (132013857.42, 13265), dx=-8, dy=6, ha="right")
label(b, "雏形", (134048257.37, 4183), dx=-4, dy=-9, ha="right", va="top")
b.set_xlim(5e3, 1.5e9); b.set_ylim(300, 30000)
b.set_xlabel("吞吐（FPS，对数）　越高越好 →"); b.set_ylabel("LUT（对数）　← 越少越好"); b.set_title("UNSW-NB15：LUT—吞吐")
fig.legend(handles=handles([
    ("FINN 稠密（雏形表 I）", "s", BLUE, False), ("FINN+ 稠密（本机实测）", "s", BLUE, True), ("雏形", "D", ORANGE, False),
    ("本工作：FINN 预训练模型", "*", AQUA, True), ("本工作：HGQ 前端", "*", AQUA, False)]),
    loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handletextpad=0.4)
note(fig, "只画了 LUT：100 万 FPS 的两个点另有 22 和 16 个 RAMB18。HGQ 前端的点只有全展开一种，没有折叠的版本。")
fig.tight_layout(rect=(0, 0.035, 1, 0.88))
fig.savefig(f"{OUT}/pareto_unsw_fps.png"); plt.close(fig)
print("ok")
