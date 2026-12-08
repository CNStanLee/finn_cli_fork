# CODES26 第二版稿子：改了什么、数据从哪来

2026-12-04。在 `TMP_PAPER/CODES26.pdf` 的基础上重建的 LaTeX 源，模板与原稿相同（IEEEtran 期刊格式、页边行号、algorithm2e、Times 正文加 CM 数学、参考文献刊名下划线）。编译好的 PDF 是 `TMP_PAPER/CODES26_v2.pdf`。

## 按你强调的定位写

1. 折叠层不用非结构稀疏引擎，只用通道向 N:M（带短索引），引擎叫 N:M-MVAU。非结构稀疏只用在全展开层。
2. FIFO 消除（层融合）单列一节（III-D），实验里单列一个案例（Case Study 3）。
3. 在 da4ml 基础上的数学优化与融合放在同一节：激活写成位切片、删常数和无用的神经元、按精度选生成器、跨层切流水。说清了同一个 HGQ 模型上加法图代价与 da4ml 相同。
4. JSC 的结论是与 HGQ 加 da4ml 持平（同条件下 LUT 之比 0.82–1.11）。da4ml 论文发表的数字照列，脚注说明那是作者的训练配方。
5. 不要 ResNet-50；大的卷积网络是 ResNet-18 和 MobileNet-V1，MobileNet-V1 与既有工作对比（表 V 里原稿的 7 行既有工作保留）。
6. 落后于 LUT 网络和 TreeLUT 照实写，不辩解。

## 编译

`/mnt/data6/finn_plus_work/tex/env/bin/tectonic main.tex`（环境变量 `XDG_CACHE_HOME=/mnt/data6/finn_plus_work/tex/cache`）。在 Overleaf 上用 pdfLaTeX 也能编译。改了 `\cite` 之后运行 `python3 make_refs.py`，改了数据之后运行 `python3 make_figs.py`。

## 标记

- 蓝字：流程的资源估计，不是布局布线后的结果。
- 红字：还没有的数据。
- 红色方括号：给作者的说明，定稿前删掉。

## 各节

| 部分 | 处理 |
|---|---|
| 摘要、引言的贡献、结论 | 按上面的定位重写 |
| II 背景 | 原文不变；da4ml 一段后面加了一句 HGQ |
| III-A 总体方法 | 原文，三种模式改为 LUTsp-MVAU、N:M-MVAU、Dense-MVAU |
| III-B N:M-MVAU | 新写：通道向 N:M、满载、短索引；新图 3。原来的 CSR/SSR 编码、tile 稀疏、式 (1)–(3) 和原图 4 删掉 |
| III-C LUT 稀疏单元 | 原文为主，加了 DA 求解器和代价估计的精度（0.86–1.11） |
| III-D 层融合与算术优化 | 新写：FINN 链路的延迟拆解（新图 4）、融合、四项优化 |
| III-E 模式选择 | 算法改成一个：在吞吐目标下按估计代价选 Dense / N:M / LUTsp，再融合。原稿按预算的瓶颈细化（原算法 2）当前流程里没有，删掉了，标了 draftnote |
| III-F 训练前端 | 新写：逐权重精度、代价按实现方式加权 |
| IV-B 算子消融（表 I） | 稠密、N:M 1:4 和 1:8、LUTsp 80/90/95%，全部实测；短索引的行待测 |
| IV-C 按 FPS 的 DSE（表 II、图 5） | UNSW-NB15 2 bit 网络。100 万 FPS 的 Prop. 行空着（要 N:M 版的模型），5M 和最高吞吐是实测 |
| IV-D 融合与算术优化（表 III） | 新案例，全部实测 |
| IV-E 小网络（表 IV、图 6） | JSC，本工作 5 个网络加 4 行同条件的 HGQ 加 da4ml |
| IV-F 端到端（表 V、表 VI、图 7、图 8） | UNSW-NB15 实测；LeNet-5 卷积核实测、整网估计；ResNet-18、MobileNet-V1 和 transformer 是估计。表 V 按同一吞吐比资源，表 VI 按同一器件比 FPS 和延迟 |
| 图 1、图 2 | 原稿的图，图里的 SSR-MVAU 和 tile sparsity 标签还没改，标题后标了 draftnote |

## 大网络（2026-12-07 填入实测）

ResNet-18 和 MobileNet-V1 换成 U55C 上的实测（目标 500 FPS，完整 FINN+ 流程，含仿真定 FIFO）。f 是布局布线后的 Fmax，FPS 和延迟是整网 RTL 仿真的帧间隔和首帧延迟除以 f，功耗是 Vivado 布线后的估计。URAM 全在深 FIFO 里，写进表 V 的脚注。

| 网络 | 表 V 的行 | 要点 |
|---|---|---|
| ResNet-18（CIFAR-100，W3A3） | HLS 稠密（FINN+ 默认）、RTL 稠密（强制）、1:4 | 和 RTL 稠密比：LUT −15%、FF −47%、BRAM −60%、DSP 387 → 15、功耗 −37%；和 HLS 默认比 LUT −50%，但大部分是 HLS 换 RTL，正文写明 |
| MobileNet-V1（ImageNet，W4A4） | 稠密（默认就是 RTL）、1:4 | LUT −19%、FF −47%、BRAM −52%、DSP 761 → 117、功耗 −33%、首帧延迟 4.0 → 2.9 ms；每 FPS 的 LUT 在表里的 MobileNet-V1 设计中最低（152，既有 200–1,152） |
| Transformer（RadioML） | 仍是流程估计 | 真实构建和 N:M 重训 |

其他改动：
- 摘要和结论加了大网络的一句话。
- 表 VI 删了延迟列：流程的延迟估计是仿真值的 9–23 倍，MobileNet-V1 的变化也估错（−1% 对 −25%）。
- 表 VI 的 ResNet-18 两行保留，加了 draftnote：稠密的 LUT 预算是 HLS 版的估计，要按 RTL 稠密重估。
- 还缺：ResNet-18 稠密模型的精度、两个网络的 N:M 重训精度、transformer。

改之前的文件备份在 `TMP_PAPER/.*_v2_before_measured.tex`。

## 2026-12-07 下午（第二轮）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| 表 I | 加了短索引 4 行（W2/W4 × 1:4/1:8）；正文补了 256×256、1024×256 两个尺寸的比例 | `/mnt/data6/finn_plus_work/nm/lane_short`、`nm/sizes`，布局布线 |
| 摘要、引言、结论的单层数字 | 改成短索引的 0.30–0.58× LUT、0.38–0.53× 块 RAM，并注明“256 个输入的层” | 同上；1024 输入的 4 bit 1:4 层 LUT 是 0.94×，正文照写 |
| III-F | 加了一段：只有 QONNX 图时如何微调到通道向图样（图上执行、量化器不动、写回同一个图） | `/mnt/data6/finn_plus_work/accuracy/nm_finetune.py` |
| IV-A 和表 V | ResNet-18 精度：稠密 70.85%，1:4 微调 73.44%，同配方微调的稠密 74.34%，1:8 71.88%，不微调 4.85%（qonnx 执行，1 万张测试图） | `accuracy/*.log` |
| 表 VI | ResNet-18 行按 RTL 稠密重估：稠密约 4.1k FPS（再高 DSP、块 RAM 不够），1:4、1:8 到 12.2k（3.0×）；脚注写明按 500 FPS 实测校正、1:4 用 97% 块 RAM；“结构上限”改成“自动折叠的上限” | `/mnt/data6/finn_plus_work/pareto/fixdev/analyze.py`、`fixdev.json` |

还在跑：ResNet-18 用微调后权重重建硬件（约 8 小时）；RadioML transformer 的 ZCU104 稠密和 1:4 构建（约 3 小时）。


## 2026-12-07 傍晚（表 II 补全）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| 表 II | 加了 1 万、10 万 FPS 两档；100 万档的 Prop. 行填上（N:M ×3 + 输出层 LUTsp，1,767 LUT，−67%）；所有吞吐量改成 Fmax ÷ RTL 仿真的帧间隔（原来用的是估计周期，稠密 1M、5M 分别从 2.17M、7.70M 改成 2.09M、6.66M）；脚注 c 写 1:4 模型的精度 | `/mnt/data6/finn_plus_work/accuracy/unsw/builds/*`、`build_1of4`，`summarize.py`；五个构建都过了整网 RTL 验证（64/64） |
| IV-C 正文 | 写明折叠档用剪成通道向 1:4 并在图上微调的模型：90.89%，同配方不剪枝 91.79%，原模型 91.89%；1 万和 10 万档流程给出同一个设计（稀疏层已在最省的折叠）；去掉了“预训练模型没有 N:M 结构所以保持稠密”的旧说法 | `accuracy/unsw/ft_*.log` |
| 图 5 | 加了 FINN+ 稠密 1 万、10 万档的点和 N:M 的两个点，箭头连同一目标的稠密和本工作；实心星 = 重训的模型（N:M 或 HGQ），空心星 = 原 2 bit 模型 | `make_figs.py` |

| 摘要、结论 | 各加一句：按吞吐目标选模式，UNSW-NB15 MLP 在 1 万到 500 万 FPS 用稠密流程 0.33–0.54× 的 LUT（结论里写明折叠档的剪枝模型掉 1.0 个点） | 表 II |

新行的设计用时空着：这些构建带验证、和别的构建同时跑，等机器空了单独计时。改之前的文件在 `.sec4_experiments_before_unsw_nm.tex`、`.make_figs_before_unsw_nm.py`。

## 2026-12-08 凌晨（RadioML transformer 实测）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| 表 V transformer 两行 | 流程估计换成 ZCU104 实测（目标 97.6k FPS，完整流程含仿真定 FIFO）。稠密 → 1:4：LUT 138,430 → 109,381（−21%），FF 179,179 → 104,452（−42%），BRAM18 553 → 319（−42%），DSP 1,212 → 156（−87%），功耗 8.86 → 4.71 W（−47%），Fmax 218 → 234 MHz，FPS 94.6k → 101.7k，首帧延迟 32.3 → 30.0 µs。1:4 精度仍是红字（没有 RadioML 2018 数据集，未重训）。脚注 a、e 补了 transformer | `/mnt/data6/finn_plus_work/pareto/rml/build_{dense,1of4}`；分模块 `paper_builds/util_hier/rml_*.rpt` |
| IV-F 正文 | 删掉“transformer 尚未构建”的估计句，换成实测：6 个稀疏层 LUT −46%、BRAM −61%、1,056 个 DSP 全部去掉；3 个 HLS 注意力节点两版相同（43.5k LUT、144 BRAM18、90 DSP，占 1:4 版 LUT 的 40%）；两版帧间隔都是 2,304 周期，比估计多 12% | 同上 |
| IV-F 正文：验证 | 照实写：输出与同一张图的 Python 执行差在输出量化器的两个步长以内，类别相同；逐节点隔离（每个节点喂 Python 参考输入）后，除注意力外所有节点（含稠密和稀疏矩阵单元）完全一致，池化前的滑窗只是输出顺序不同、池化后一致；偏差出在 FINN+ 的 HLS 注意力 | `pareto/rml/nodewise/`（`nodewise.py`、`isolate.py`、`swg_check.py`） |
| 摘要、结论 | 大网络那句加上 transformer：LUT −15–21%、BRAM −42–60%、DSP −85–96%、功耗 −33–47%；结论里矩阵层单独的 LUT 节省改为 19–44% | 表 V |
| draftnote | 估计误差一条加了 transformer（矩阵单元估计误差 10% 以内、BRAM 完全一致，但注意力、FIFO、位宽转换器没估计）；表 VI 的 RadioML 两行要按实测重新校正 | — |

构建过程：第一次跑到 OOC 综合时失败，原因是 3,072 深的 URAM FIFO 综合不过（`paper-rml` 漏合了 fifo.sv 的修复）。12-07 19:12 在 `run/paper-rml2` 上从拼接 IP 那一步续跑，12-08 02:02 两个都完成。改之前的文件：`.results_large_before_rml.tex`、`.text_large_before_rml.tex`、`.main_before_rml.tex`、`.sec5_conclusion_before_rml.tex`。

## 2026-12-08 早上（RadioML 精度）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| 表 V transformer 稠密精度 | 70.76 → 71.31。71.31 是在 finn-transformers 的评测划分上测的（SNR ≥ −6 dB，186,778 帧，标签与它的 `classes.csv` 逐个一致），和 1:4 用同一套评测。70.76 来自别的环境：它 `classes.csv` 里的预测只有 92.65% 和这里相同；而 QONNX 导出图在这里与 PyTorch 100% 一致 | `/mnt/data6/finn_plus_work/accuracy/rml/eval` |
| 表 V transformer 1:4 精度 | 仍是红字。不重训只有 10.72%。第一轮微调（峰值学习率 5e-4）作废：同配方稠密对照也从 71.31% 掉到 67.27%；而且训练把两个相邻量化器的尺度恰好调成 1:2，导出的阈值模型在平局上和 PyTorch 舍入方向不同，导出验证失败。现在激活尺度冻结后重训，导出与 PyTorch 在 500 帧上 100% 一致 | `accuracy/rml/ft3_*`；问题记录见 `dev_notes/finn_plus_issue_drafts.md` 第 15 条 |

改之前的文件：`.results_large_before_rmlacc.tex`。
| 表 V ResNet-18 1:4 行 | 改用微调后模型的重建（精度 73.44% 和硬件现在是同一个模型）：LUT 42,517 → 42,800，FF 31,304 → 31,125，BRAM18 1,120 → 1,151，DSP 15，Fmax 256 → 271 MHz，首帧延迟 4.93 → 4.63 ms，FPS 651 → 690，功耗 5.96 → 6.00 W | `/mnt/data6/finn_plus_work/paper_builds/r18_1of4_ft`；分模块 `paper_builds/util_hier/r18_1of4_ft.rpt`（`hier_groups.py`） |
| IV-F 正文、摘要、结论 | 跟着改：对 RTL 稠密 FF −48%、BRAM −59%；矩阵层 LUT −18%、BRAM −61%（MobileNet-V1 仍是 −26%、−62%）；FIFO 和位宽转换器 −33%；271 MHz；首帧 4.6 ms；摘要和结论的块 RAM 范围 42–60% → 42–59%，矩阵层 LUT 范围 19–44% → 18–44%；draftnote 删掉“重建在跑”，transformer 精度那句按实测改 | 同上 |

ResNet-18 重建：12-08 早上我的调试输出写满了 /mnt/data6，OOC 综合里 4 个子综合失败；从拼接 IP 续跑 OOC（Vivado 自己重跑了失败的子综合），20 分钟完成。改之前的文件：`.*_before_r18ft.tex`。

## 2026-12-08 07:10（RadioML 1:4 微调完成）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| 表 V transformer 1:4 精度 | 红字 → **66.76%**（稠密 71.31%，差 4.6 个点；不微调 10.7%）。配方：40 轮，Adam，OneCycle 调度，峰值学习率 5e-4（前 10% 升温，之后余弦下降），权重衰减 1e-5，从稠密模型蒸馏（KD 0.5），16 个激活尺度冻结。学习率 2e-4 那一组 66.05%，取 5e-4。按 SNR：10 dB 以上 79.2–79.9%（稠密 83.9–84.8%） | `/mnt/data6/finn_plus_work/accuracy/rml/ft3_1of4_lr5e-4/log.json` |
| 表 V 脚注 | transformer 行从脚注 c 移到新脚注 h：微调 40 轮、蒸馏、不微调 10.7%、硬件行仍是微调前权重建的（同样的模式和折叠）。脚注 c 只剩 MobileNet-V1 | 同上 |
| IV-A 实验设置 | transformer 不再写“不重训”，改成说明微调配方和评测集（186,778 帧，SNR −6 到 30 dB）；draftnote 只剩 MobileNet-V1 | |
| IV-F 正文 | 加一句：微调 40 轮后 66.8%，比稠密低 4.6 个点；10 dB 以上 79–80% 对 84–85%；不微调 10.7% | |
| 摘要、结论 | 摘要加“transformer 与稠密差 4.6 个点”；两处 draftnote 只剩 MobileNet-V1 | |

还在跑：同配方的稠密对照（`ft3_dense_lr5e-4`，约 09:40 完成），以及用微调后权重的重建（`pareto/rml/build_1of4_ft`，导出与核对之后自动开始）。改之前的文件：`.*_before_rmlft.tex`。

## 2026-12-08 09:40（RadioML 稠密对照、2:4）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| 表 V 脚注 h | 加“同配方微调的稠密模型 70.37%” | `accuracy/rml/ft3_dense_lr5e-4/log.json` |
| IV-A 实验设置 | transformer 也写明“稠密模型同样微调作对照” | |
| IV-F 正文 | 1:4 比同配方稠密低 3.6 个点（70.4%），比原模型低 4.6（71.3%）；12 dB 起 79–80% 对 83–84%（原来写“10 dB 以上 79–80% 对 84–85%”不准：10 dB 那一档 1:4 是 77.5%）；加 2:4：69.3%，低 1.1 个点（不微调 36.8%） | `ft3_2of4_lr5e-4/log.json` |
| 摘要 | “transformer 与稠密差 4.6 个点” → “与同样训练的稠密模型差 3.6 个点”（和 ResNet-18 的说法一致） | |
| draftnote | 待做：微调权重的重建；2:8（与 1:4 同稀疏度、8 个一组），用来区分稀疏度本身和 1:4 分组的代价 | 2:8 在跑：`ft3_2of8_lr5e-4` |

改之前的文件：`.*_before_rmlctrl.tex`。

## 2026-12-08 11:00（RadioML 2:8）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| IV-F 正文 | 加 2:8：与 1:4 同稀疏度、8 个里任选 2 个，微调后 66.64%，和 1:4 的 66.76% 相同（不微调 13.04%）。结论：掉的点来自稀疏度本身，不是通道对齐的 4 个一组 | `accuracy/rml/ft3_2of8_lr5e-4/log.json` |
| draftnote | 只剩“微调权重的重建” | |

改之前的文件：`.*_before_rml2of8.tex`。

## 2026-12-08 12:05（RadioML 1:4 用微调权重重建）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| 表 V transformer 1:4 行 | 换成用微调后权重（66.76%）的构建：LUT 109,381 → 108,644，FF 104,452 → 103,777，BRAM18 319、DSP 156 不变，功耗 4.71 → 4.67 W；**Fmax 234 → 218 MHz**，所以首帧延迟 30.0 → 32.3 µs、FPS 101.7k → 94.5k（周期数不变：帧间隔 2,304，首帧 7,035）。延迟和 FPS 不再加粗：和稠密（218 MHz、32.3 µs、94.6k）相同 | `/mnt/data6/finn_plus_work/pareto/rml/build_1of4_ft`；分模块 `paper_builds/util_hier/rml_1of4_ft.rpt` |
| 表 V 脚注 h | 删掉“硬件用微调前的权重建” | |
| IV-F 正文 | LUT −21% → −22%；6 个稀疏层 LUT −46% → −47%（BRAM −61% 不变）；“1:4 在 234 MHz 闭合、所以 102k 对 95k FPS”改成“两者都在 218 MHz 闭合、都是 95k FPS；微调前权重的那次构建到了 234 MHz，频率差在布局布线的波动，不在设计” | 同上 |
| 摘要、结论 | LUT 范围 15–21% → 15–22%；结论里矩阵层 LUT 范围 18–44% → 18–45%（transformer 全部 8 个矩阵单元 −44.5%） | |
| draftnote | 删“重建待做”；加一句：同一个 1:4 transformer 两次布局布线 218 和 234 MHz，所以两个 CNN 稀疏设计的更高频率（271 对 242、235 对 225 MHz）可能也在这个波动范围内，要扫时钟目标或多个种子才能定 | |

改之前的文件：`.*_before_rmlftbuild.tex`。

## 2026-12-08 14:50（RadioML 1:4 在 195k FPS 实测，表 VI）

| 部分 | 改动 | 数据来源 |
|---|---|---|
| 表 VI 标题 | “流程估计，200 MHz” → “200 MHz；RadioML 是构建加仿真，其余是流程估计” | |
| 表 VI RadioML 行 | 稠密 97.6k → **86.8k**（200 MHz 下的仿真帧间隔 2,304 周期；97.6k 是目标）；1:4 估计 195k、2.0× → **156k、1.8×**（帧间隔 1,280 周期），不再标蓝 | `pareto/rml/build_1of4_195k/output/report/{ooc_synth_and_timing,rtlsim_performance}.json` |
| 表 VI 脚注 f | 改写：两版的目标、帧间隔、块 RAM（553 和 621/624，估计 99%）、LUT 81%（估计 86%）；两版都比流程目标多 256 周期/帧；按布线后频率 218 和 204 MHz 是 94.6k 和 159k FPS（1.7×） | 同上 |
| IV-F 正文（表 VI 段） | “流程到 195k、估计 99% 块 RAM、2.0×” → 实测：621/624 块 RAM、81% LUT、204 MHz 闭合；1,280 对 2,304 周期，200 MHz 下 1.8×，按各自频率 1.7×；延迟 7,043 → 4,005 周期（−43%）；Vivado 功耗 8.4 对 8.9 W，每帧 53 对 94 µJ。注意力节点：3 个从 97.6k 到 195k 翻倍，282 块 RAM、78k LUT（全设计的 45% 和 42%）；1:4 矩阵单元在两倍吞吐下仍比稠密的少用块 RAM（339 对 408） | 分模块 `paper_builds/util_hier/rml_1of4_195k.rpt` |
| draftnote | “表 VI 是估计” → “除 RadioML 行外是估计”；删“1:4 在 195k 的构建在跑”；加：195k 的构建用的是微调前的权重（97.6k 时两者 LUT 差 <1%，块 RAM、DSP、周期相同）；多出的 256 周期还没定位到节点 | |

改之前的文件：`.text_large_before_rml195k.tex`。
