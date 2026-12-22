# 原始数据地图（/mnt/data6/finn_plus_work）

构建目录的通用结构：`build.yaml`、`model_path.txt`、`note.txt`（来历和失败记录）、`console.log`、`result.txt`、
`output/report/*.json`、`output/build_dataflow.log`、`FINN_TMP/`（已削减的构建只剩布线后 DCP、`ooc_*.rpt`、
`simulation_results_*`、`simulation_logfiles`、`fifo_results`）。清理时删掉的路径记在 `CLEANUP_2026-12-08.txt`。

| 内容 | 位置 | 说明 |
|---|---|---|
| RadioML 构建 | `pareto/rml/build_dense`、`build_1of4`（微调前）、`build_1of4_ft`、`build_1of4_195k`、`build_1of4_195k_ft`（排队） | 折叠 `pareto/rml/folding_sparse.yml`；专用化 `src/finn/benchmarking/dut/transformer_specialization.json` |
| RadioML 估计扫描 | `pareto/rml/est_sweep/<dense或1of4>_<fps>`、`est_*_97600` | 只到估计报告 |
| ResNet-18 / MobileNet-V1 构建 | `paper_builds/r18_dense`、`r18_dense_rtl`、`r18_1of4`、`r18_1of4_ft`、`mnv1_dense`、`mnv1_1of4` | U55C；延迟在 `FINN_TMP/simulation_results_*` |
| 分模块资源 | `paper_builds/util_hier/*.rpt`，`hier.tcl`、`hier_groups.py`、`run*.sh` | 对布线后 DCP 做 `report_utilization -hierarchical` |
| 表 II 计时 | `ablation/timing/unsw-nm/<dense或hybrid>@<fps>/result.txt`；12-07 作废的在 `void_1207/` | `run.sh`、`run_dense1m.sh`、`runs.txt` |
| UNSW / JSC 基线构建 | `baselines/synth/<网络>/<变体>/`，汇总 `baselines/summarize_builds.py` | 表 II 的 1M 稠密行来自 `baselines/synth/cybsec-mlp-w2a2/dense` |
| 估计（无构建） | `baselines/estimate*`、`pareto/est` | |
| 单层消融 | `ablation/core`、`ablation/synth`、`ablation/est`；`summarize_ablation.py` | 表 I（256×64 等） |
| 短索引 | `shortidx/` | |
| DA 数学 / da4ml | `da_math/`（`summarize_b.py`、`out/`） | |
| HGQ | `hgq/`（`runs/A`、`runs/B` 的 `history.json`，`hw/`） | `site/`、`site_gpu/` 是装的包，不是数据 |
| JSC | `jsc/`（`sweep*.txt`、`summary.py`、`hw/`、`syn/`） | |
| 延迟 / FIFO 研究 | `latency/`、`fifo_sizing_study/`、`fifo_uram_repro/` | |
| 功耗 | `power/` | Vivado 估计 |
| 精度：RadioML | `accuracy/rml/<运行名>/log.json`、`result.txt`；导出 `accuracy/rml/export_ft3/` | 训练脚本 `rml_nm.py`；车道对齐掩码 `dev_notes/nm_handoff/lane_nm.py` |
| 精度：ResNet-18 | `accuracy/r18_*.log`、`accuracy/*_qonnx.log`、`accuracy/resnet18_*_ft.onnx` | `nm_finetune.py` |
| 精度：UNSW-NB15 | `accuracy/unsw/` | `nm_finetune_unsw.py` |
| 精度：MobileNet-V1 | `accuracy/mnv1/`（`chain.sh`、`runs/`） | 等 ImageNet：`/mnt/data6/datasets/imagenet/wait_and_fetch.sh` |
| 数据集 | `/mnt/data6/datasets/radioml`（20 GB）、`/mnt/data6/datasets/imagenet` | |
| 监控 | `watchdog/watchdog.py`、`jobs.json`、`state.json` | |
| 进度页数据 | `/mnt/data6/prj/finn_cli_fork/dev_notes/progress/*.json`（由 `make_data.py`、`jobs.py` 生成） | 每一行都注明了来源 |
| 论文（旧，停用） | `/mnt/data6/prj/finn_cli_fork/TMP_PAPER/CODES26_v2` | |
| 精度：ResNet-18 的各种模式 | `accuracy/pattern/`（`run.log`、`run_pattern9.sh`、作废的在 `void_1222/`） | 每次 29 分钟；`ablation/x62/predict.py` 用单层损失之和预测 |
| UNSW-NB15 五目标三种子 | `ablation/x63/all45.json`，新建的在 `ablation/x63/placed/`，旧的在 `ablation/x46/`、`ablation/x45/` | 图 18、表 8 |
| 按目标选比例 | `ablation/x62/`（`excess_at4.json`、`predict.json`） | 图 22 |
| 稠密单元用 DSP | `ablation/x64/*.json` | 5.7 |
| 单层对照（车道、窗口、多路器引擎） | `nm/{x1a,x1b,x1c,sizes,lane_short,mux}` | 图 14、15 |
| 板上功耗 | `board_power/u55c/pairs.json`、`board_power/RESULTS.md`、`board_power/zcu104/results/` | 表 13、图 23 |
| 整网 RTL 输出校验 | `paper_builds/check_rtl/<构建>.txt`、`queue.log` | 5.1 |

源码树（git worktree，都在 `/mnt/data6/finn_plus_work/worktrees/`）：`paper-rml2`（run/paper-rml2，RadioML 构建用）、
`paper-rml`（计时构建用）、`paper-run`（ResNet-18）、`paper-run2`（MobileNet-V1），以及各功能分支。都已推到 fork。
- `ablation/x55/sweep/*/output/intermediate_models/*.onnx` 已逐个压成 `.onnx.zst`（12-22，省 3.4 GB）；`x62/sweep62.sh` 从 `pre_<ratio>` 起步，要用时先解压。报告文件没有动。
