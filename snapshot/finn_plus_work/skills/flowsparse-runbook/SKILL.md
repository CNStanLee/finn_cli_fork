---
name: flowsparse-runbook
description: FlowSparse（FINN+ 上的 N:M 稀疏折叠引擎、短索引稀疏 RTL MVU、DA 展开与融合，CODES26 论文）的操作手册和数据地图：原始结果在哪、怎么一条命令汇总所有构建的资源 / 频率 / 吞吐 / 延迟、怎么读分模块报告和精度日志、怎么排 FINN 构建和微调作业（内存上限、核 6-19、监控）、怎么改论文和进度页、推送规则，以及踩过的坑（注意力综合内存、FIFO/URAM、磁盘写满、Fmax 波动、取整平局）。只要用户提到 FlowSparse、N:M、1:4 / 2:4 / 2:8、稀疏 MVAU、短索引、LUTsp、DA、融合、finn_plus_work、CODES26、表 II / V / VI、RadioML transformer、ResNet-18 或 MobileNet-V1 的 U55C 构建、UNSW-NB15、JSC、进度页、计时构建、195k，或者说“复工”“切系统回来”“继续”“分析结果”“现在进展到哪”，就先读这份 skill，即使用户没有点名它。
---

# FlowSparse 操作手册

数字以原始数据为准，这份手册只告诉你去哪找、怎么算、哪些坑踩过。状态快照（2026-12-08）在 `references/state.md`，
原始数据的完整地图在 `references/data-map.md`，踩过的坑在 `references/lessons.md`。

路径约定：
- 代码仓库（用户的 fork）：`/mnt/data6/prj/finn_cli_fork`，工作分支 `feature/sparse-mvau-short-index`
- 实验工作区：`/mnt/data6/finn_plus_work`（不在 git 里；脚本和报告的副本在 fork 的 `wip/flowsparse-snapshot` 分支）
- 论文：`/mnt/data6/prj/finn_cli_fork/TMP_PAPER/CODES26_v2`（本地忽略，不进代码分支）
- 进度页：https://claude.ai/artifact/KGmZmLnKyy5uAyhtTX8PvE ，数据由 `dev_notes/progress/make_data.py` 和 `jobs.py` 生成
- 环境：`source /mnt/data6/finn_plus_work/env.sh`（无 Docker 的 FINN+；`finn build` 用仓库的 `.venv`）

## 1. 复工先做（切系统、重启或新会话之后）

1. 读 `/mnt/data6/finn_plus_work/RESUME_2026-12-08.md`（如果还在），看切换时在跑什么。
2. `systemctl --user list-units 'unsw-*' 'rml-*' 'r18-*' 'mnv1-*'` 看有没有作业在跑；`df -h / /mnt/data6`、`free -g`。
3. 没在跑就在后台起 `/mnt/data6/finn_plus_work/resume_after_switch.sh`（跳过已有成功结果的构建，按原顺序续跑），
   再起监控 `cd /mnt/data6/finn_plus_work/watchdog && python3 watchdog.py`（后台，事件发生就退出，处理完再起）。
4. 用第 2 节的命令把所有构建汇总一遍，和 `references/state.md` 对照，看有没有新结果要填进论文和进度页。

## 2. 分析结果

**所有构建一张表**（资源、Fmax、功耗、仿真帧间隔和首帧延迟，以及按 Fmax 和 200 MHz 折算的 FPS）：

```bash
python3 /mnt/data6/finn_plus_work/skills/flowsparse-runbook/scripts/collect_results.py --grep pareto/rml
python3 /mnt/data6/finn_plus_work/skills/flowsparse-runbook/scripts/collect_results.py --grep paper_builds
python3 /mnt/data6/finn_plus_work/skills/flowsparse-runbook/scripts/collect_results.py --csv > /tmp/all_builds.csv
```

它读的是每个构建目录里的原始文件：
- `output/report/ooc_synth_and_timing.json`：布线后 LUT、FF、DSP、URAM、`BRAM_36K`/`BRAM_18K`、WNS、`fmax_mhz`、`total_power_W`。
  论文里块 RAM 一律用 BRAM18 计：`2 × BRAM_36K + BRAM_18K`。ZCU104（xczu7ev）共 624 个 BRAM18、230,400 LUT、1,728 DSP。
- `output/report/rtlsim_performance.json`：整网仿真的帧间隔 `intervals` 和首帧 `latency_cycles`。FPS = Fmax / 帧间隔。
  U55C 的 ResNet-18 和 MobileNet-V1 没有这个文件，延迟来自 `FINN_TMP` 里保留的 `simulation_results_*`（见 data-map）。
- `result.txt`：`<退出码> <秒数>`；只是最后一次运行的时长，续跑过的构建总时长看 `make_data.py` 的 `DTIME`。
- `output/report/estimate_*.json`：流程的估计（逐层周期、资源），用来和实测比估计误差。

**分模块资源**（矩阵单元、阈值、FIFO、注意力各占多少）：对布线后的 DCP 跑 `paper_builds/util_hier/run_rml.sh <名字>`
（或 `run.sh`、`run_mnv1.sh`），再 `python3 paper_builds/util_hier/hier_groups.py a.rpt b.rpt` 分组汇总。
注意力节点被归在 “other” 里，逐节点看 `.rpt` 中 `ScaledDotProductAttention_hls_*` 的行。

**精度**：`accuracy/rml/<运行名>/log.json`（`epochs[].valid`、`finetuned_eval`）和 `result.txt`；
ResNet-18 在 `accuracy/r18_*.log`、`accuracy/*_qonnx.log`；MobileNet-V1 等 ImageNet，链在 `accuracy/mnv1/chain.sh`。

**每个数字的出处**：`dev_notes/progress/make_data.py` 里每一行都写了来源目录；论文的每次改动和数据来源记在
`TMP_PAPER/CODES26_v2/CHANGES.md`。要核对论文里的某个数，先 grep 这两个文件。

## 3. 跑作业的规矩（这台机器是用户的桌面机）

- 一律 `systemd-run --user --scope --unit=<名字> -q -p MemoryMax=<n>G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 <命令>`。
  核 0-5 留给用户；所有作业实际峰值之和压在约 50 GB 以内（机器 62 GB，只有 2 GB swap）。
- FINN 构建：`/mnt/data6/finn_plus_work/paper_builds/run_build.sh <含 build.yaml 和 model_path.txt 的目录> <源码树>`；
  源码树用 `worktrees/paper-rml2`（RadioML）或对应的 `run/paper-*` 分支 worktree。`FINN_WORKERS` 决定逐层仿真的进程数。
- 每个长作业都登记进 `watchdog/jobs.json`（name、dir、unit），事件（DONE、DIED、STALL、MEM、DISK…）一来就处理并重起监控。
- 计时构建（表 II 的设计用时）必须单独跑：和 Vivado 共用核时逐层仿真会慢几倍，12-07 的计时因此作废。
- 停作业只按自己记下的 unit 名或 PID 停，绝不按模式匹配杀进程（曾经杀掉过 VS Code 和会话）。
- 不要改 bash 正在执行的脚本，也不要改正在跑的构建所用的源码树。
- 大文件、缓存、临时目录、`--build-path` 都放 `/mnt/data6`；根分区小。构建跑完后用 `cleanup_finished_builds.sh`
  （改它的构建列表）把 FINN_TMP 削到布线后 DCP 和报告，删掉的路径记在清单里。

## 4. 改论文和进度页

- 论文：先备份成 `.<文件>_before_<事件>.tex`，改完编译
  `cd TMP_PAPER/CODES26_v2 && XDG_CACHE_HOME=/mnt/data6/finn_plus_work/tex/cache /mnt/data6/finn_plus_work/tex/env/bin/tectonic main.tex && cp main.pdf ../CODES26_v2.pdf`，
  再在 `CHANGES.md` 记一节（改了什么、数据来源、备份文件名）。`\est{}`（蓝色）标流程的估计，实测值不加。
  表 V 的数字是 `results_large.tex` 里的宏（如 `\TsLut`、`\TdPow`），表 VI 和 IV-F 正文在 `text_large.tex`。
- 论文定位：只讲 N:M 折叠引擎；贡献是 FIFO 消除和 da4ml 上的数学；和 HGQ+da4ml 持平；不做 ResNet-50（保留 ResNet-18、MobileNet-V1）。
  每个基准都要有和既有工作的完整对比表，自己的行填实测或预期值。
- 进度页：改 `dev_notes/progress/make_data.py` / `jobs.py` → `python3 make_data.py && python3 jobs.py` →
  对比哪些 json 变了 → `upload_asset` 上传 → `db_write` 更新 `datasets/<名字>` 的 `source.url` 和 `updated.at`（带 ifVersion）。

## 5. 推送规则

- 只推用户自己的 fork（`origin` = CNStanLee/finn_cli_fork）。上游 FINN 和 FINN+ 的分支一律不碰；`finn-plus` 远端的 push 已禁用。
- 没有用户许可，不向上游开 PR、issue 或评论；issue 草稿在 `dev_notes/finn_plus_issue_drafts.md`，由用户自己提。
- fork 是公开的。论文和实验副本在 `wip/flowsparse-snapshot` 分支（用户 12-08 同意公开）；更新快照时在
  `worktrees/snapshot` 里重新复制、提交、推送。
- 新文件的版权头：RTL `Copyright (C) 2026, Changhong Li`；Python `# Copyright (C) 2026, Changhong Li` /
  `# All rights reserved.` / `# SPDX-License-Identifier: BSD-3-Clause`。

## 6. 和用户相处

- 用中文回复。一直往下做，不要每步都问；做了哪些选择就汇报哪些选择。
- 长作业要自己监控，卡住了马上处理，不要等用户催。
- 计划和结果都要有对比表和数字（预期值或实测值），关键表直接放在回复里。
