# 踩过的坑（别再重跑已经有答案的实验）

## 机器和作业

- 2026-12-03 一次起了 12 个扫描、4 个扫描和 5 个 Vivado，Python 占了约 38 GB，OOM 杀掉了浏览器和会话。之后一律内存上限的 scope，峰值之和不超过约 50 GB。
- 2026-12-06 两个 MobileNet 构建的整网仿真（每个节点一个自旋进程，共 282 个）吃满 20 个核。之后一律 `taskset -c 6-19 nice -n 19`。`CPUQuota` 在用户 systemd 下不起作用。
- 2026-12-05 用 `pgrep -f` 加 `systemctl stop` 按模式停作业，杀掉了 VS Code 和会话。只按 unit 名或记下的 PID 停。
- 2026-12-08 一个打开 `keep_intermediates` 的调试 onnx-passes 在 20 分钟里写了 5,551 个模型（50 GB），把盘写满，杀掉了 RadioML 195k 构建和 ResNet-18 的 4 个 OOC。穷举式流程绝不打开逐 pass 转储；未知写入量的调试放后台并用 `du` 循环看着。
- 计时构建必须单独跑：逐层仿真的进程每次等待都让出 CPU，和 Vivado 共用核时会慢好几倍。
- MemoryMax 的 scope 里，Vivado 的并行综合子进程被 OOM 杀掉后，主进程不退出，会一直挂着等（RISC-V 会话 2026-12-18 挂了 47 分钟）。作业启动时把自己 cgroup 的 memory.oom.group 写成 1，撞上限时整组一起结束。

## FINN+ 构建

- 逐层仿真进程数 = (scope 内存上限 − 已用) // 10 GiB（`feature/simbuild-available-memory`）。要 2 个进程就给 ≥ 25G；22G 时 ResNet-18 只有 1 个进程，这一步 6.2 小时。
- 参考峰值：ResNet-18 一个进程约 10 GB；两个 MobileNet 各 2 个进程合计 26.3 GB；RadioML 注意力节点单独综合在 97.6k 时 2.5 GB，**在 195k 时 9.7 GB**（缓冲翻倍）。195k 构建在 14G 上限下被 OOM 杀过，要 ≥ 24G 且 `FINN_WORKERS=1`。RadioML 微调（GPU）常驻约 9.6 GB（数据集在内存里）。
- 深于 2028 的 FIFO 走 URAM 时，FINN+ 的 `fifo.sv` 综合不过：要 `feature/fifo-uram-elaboration` 的修复（ResNet-18 和 RadioML 都在 OOC 综合时失败过一次，从拼接 IP 续跑）。
- Vivado 打包逐节点仿真偶尔段错误：`fix/simbuild-retry` 让它重试一次。
- Vitis HLS 2022.2 下 HLS 注意力对象要是 static：`fix/attention-hls-static`。
- 流程的估计不含注意力节点、FIFO 和位宽转换器：RadioML 1:4 估计 57k LUT、实测 109k；矩阵单元估计在 10% 以内，块 RAM 准确。
- 流程的延迟估计是仿真值的 8–23 倍，不能用；表 VI 删掉了延迟列。
- RadioML 的实测帧间隔比流程目标多 256 周期（97.6k 和 195k 都是），注意力的周期估计假设内部各阶段完全重叠。
- 包一层 `finn build` 的脚本（比如 ablation/x45/fold_pilot.py）一定要有 `if __name__ == "__main__"`：FINN 的进程池用 spawn，每个工作进程会重新导入主脚本，没有这层保护就会各自从第一步重跑整个构建。r18_reorder_lr_12k 因此 12-18 到 12-20 空转了 42 小时，小设计不用进程池，所以没暴露。等待脚本要检查 step_qonnx_to_finn 是否出现了第二次。
- 折叠搜索先按索引位数最少定窗口、再比代价，会把浅而宽的权重存储挤掉：UNSW-NB15 在 100 万 FPS 比 200 万还贵。窗口要和折叠一起按代价比（`feature/sparse-window-by-cost`）。
- 三个工作进程的 ResNet-18 前半段要 `FINN_SIM_BUILD_GIB=7` 和 MemoryMax 24G，否则只开一个进程，慢三倍。
- 整网仿真的输入要按帧间隔喂，还要带上 HLS 的 `.dat` 表，否则输出全错而构建没有错。
- 稠密 3 bit 单元改用 DSP 做乘法省不了 LUT（ResNet-18 12k 的 13 个 2,304 条 lane 的单元合计 487,568 对 476,760，`ablation/x64/compare.json`），加法树和权重存储留在 LUT 里。

## 精度和导出

- RadioML 第一轮微调（lr 5e-4，20 轮）把相邻两个量化器的尺度调成恰好 1:2，24% 的输入落在 .5 上：PyTorch 向偶数舍入、硬件阈值进位，导出后 300 帧里 23 帧类别变了。解决：`--freeze-act-scales` 冻结 16 个激活尺度，只训权重。
- 学习率太高时稠密对照也会掉（20 轮 5e-4 稠密掉到 67.27%）；所以每个稀疏结果都要配一个同配方的稠密对照。
- finn-transformers 记的 70.76% 来自别的环境；在它自己的评测划分上测发布权重是 71.31%。
- 导出后要和 PyTorch 逐帧比类别（`stream_vs_torch.py`，2000 帧）并检查车道 1:4（`dev_notes/nm_handoff/check_onnx.py`），再去建硬件。
- 掩码错误（2026-12-22）：`nm_finetune.py` 只在一半以上是零的层里保持掩码，剪得轻的层被训成部分稠密，得到的精度偏高或偏低都说不准。改后每层都保持；写出的模型要数一遍零。

## 结论的边界

- Fmax 在布局布线之间波动：同一个 1:4 transformer 两次是 218 和 234 MHz。别把 CNN 稀疏设计的更高 Fmax（271 对 242、235 对 225 MHz）说成稀疏的功劳，除非扫过时钟目标或种子。
- 早期表里的功耗是 Vivado 布线后的估计；论文表 13 是板上实测，两者不要混用。
- 195k 的构建用的是微调前权重；97.6k 时微调前后 LUT 差不到 1%，块 RAM、DSP、周期相同。
- **帧间隔的口径**：FINN 自带的整网仿真只有五帧，FIFO 还没填满，单元一样快的设计间隔偏长 8–11%（ResNet-18 12k：18,176 拍）。十帧仿真到第十帧就稳定（16,775 / 16,861 拍），和板上折算的 16,785 / 16,872 差不到 0.1%。同一张表里不要把板上换算的间隔和五帧仿真的混在一起（12-22 改过一次）。脚本 `paper_builds/check_rtl/steady.sh`、`steady_now.py`。
- **和默认 HLS 稠密单元比时先看输入向量**：HLS 的 MVAU 把整个输入向量放在寄存器里，用多路选择器挑字，每 bit 约 0.32 LUT；低吞吐时这是大头（ResNet-18 500 FPS 占 RTL 版本所省 LUT 的 86%）。所以“图案省了多少”要对 RTL 稠密版本看。
- 整网仿真的速度提醒阈值在 `watchdog.py` 的 `SIM_MIN_RATE`，大设计独占八核也只有 230–250 拍/秒，现在设 100。
