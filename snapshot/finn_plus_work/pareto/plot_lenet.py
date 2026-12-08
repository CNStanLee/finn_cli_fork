"""LeNet-5: the two convolution kernels of HGQ-trained models, accuracy against LUTs (measured)."""
src = open("/mnt/data6/finn_plus_work/pareto/plots.py").read()
exec(src[:src.index("# ------------------------------------------------------------------ JSC")])
DEFAULT = [(11890, 98.70)]                                         # every layer counted once, 240 epochs
W240 = [(5620, 98.47), (4926, 98.03), (4022, 97.90)]               # convolutions weighted 50x, 240 epochs
W1500 = [(5673, 98.66), (4341, 98.46), (3792, 98.32), (2727, 98.02)]   # convolutions weighted 50x, 1,500 epochs
fig, a = plt.subplots(1, 1, figsize=(7.6, 4.9))
a.set_xscale("log")
a.axvline(2000, color="#9a9a9a", lw=1.0, ls=(0, (4, 3)), zorder=1)
a.axhline(97.82, color="#9a9a9a", lw=1.0, ls=(0, (4, 3)), zorder=1)
a.plot(*zip(*sorted(W240)), "-", color=BLUE, lw=1.4, zorder=2)
a.plot(*zip(*sorted(W1500)), "-", color=AQUA, lw=1.8, zorder=3)
pts(a, DEFAULT, "o", GRAY, size=8)
pts(a, W240, "s", BLUE, size=7.5)
pts(a, W1500, "*", AQUA, size=15, zorder=5)
label(a, "98.02%，2,727", (2727, 98.02), dx=8, dy=-4, va="top")
label(a, "98.32%，3,792", (3792, 98.32), dx=-8, dy=4, ha="right")
label(a, "98.66%，5,673", (5673, 98.66), dx=-8, dy=4, ha="right")
label(a, "98.03%，4,926", (4926, 98.03), dx=8, dy=-4, va="top")
label(a, "98.70%，11,890", (11890, 98.70), dx=-8, dy=-6, ha="right", va="top")
label(a, "上一版的假设\n约 2,000", (2000, 98.72), dx=6, dy=0, va="center", color=SUB)
label(a, "雏形的精度 97.82%", (13500, 97.82), dx=0, dy=4, ha="right", color=SUB)
a.set_xlim(1700, 14000); a.set_ylim(97.7, 98.85)
a.set_xticks([2000, 3000, 4000, 6000, 8000, 12000]); a.set_xticklabels(["2,000", "3,000", "4,000", "6,000", "8,000", "12,000"]); a.minorticks_off()
a.set_xlabel("两个卷积核合计的 LUT（对数）　← 越少越好"); a.set_ylabel("整网测试精度（%）　越高越好 →")
a.set_title("LeNet-5：HGQ 训练的两个卷积核")
fig.legend(handles=handles([
    ("每层代价计一次，240 轮", "o", GRAY, False), ("卷积代价按 50 倍计，240 轮", "s", BLUE, False), ("卷积代价按 50 倍计，1,500 轮", "*", AQUA, False)]),
    loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=1.6, handletextpad=0.4)
note(fig, "xczu7ev 上 200 MHz 约束的布局布线结果，RTL 仿真与模型逐位一致。只含两个卷积核，不含全连接层、滑窗和池化。")
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
fig.savefig(f"{OUT}/pareto_lenet_conv.png"); plt.close(fig)
print("ok")
