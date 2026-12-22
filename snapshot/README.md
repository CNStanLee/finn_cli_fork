# FlowSparse snapshot, 2026-12-22

A copy of the work outside the code branches, first taken on 2026-12-08 and refreshed on 2026-12-22. Nothing here is imported by FINN+.

| Folder | Contents | Source |
|---|---|---|
| `paper/` | CODES26 paper draft: LaTeX sources (`CODES26_v2/`), compiled PDF (`CODES26_v2.pdf`), change log (`CODES26_v2/CHANGES.md`) | `TMP_PAPER/` |
| `dev_notes/` | Plans, issue drafts, N:M handoff tools, progress-page scripts and data (`progress/make_data.py`, `progress/jobs.py`, `*.json`) | `dev_notes/` (excluded from git by `.git/info/exclude`) |
| `all_builds_2026-12-22.csv` | One row per placed design: resources, Fmax, estimated power, interval and latency in cycles, model | `collect_results.py --csv` |
| `finn_plus_work/` | Experiment scripts, build configs (`build.yaml`, folding files), reports (`output/report/*.json`, `*.rpt`), accuracy logs (`log.json`, `result.txt`), watchdog | `/mnt/data6/finn_plus_work` |

New since 2026-12-10, all in `finn_plus_work/`: selection over runs of layers and its cost model (`ablation/x17` to `x46`), input reordering and
shallow weights in LUTs (`ablation/reorder`, `x42`, `x50`), index windows (`ablation/x63`), dense units with DSP blocks (`ablation/x64`), fusion step by
step (`ladder/`), pruning patterns and ratios per layer (`accuracy/pattern`, `ablation/x55`), LeNet-5 with both kinds of sparsity (`lenet_mx/`),
HGQ models (`hgq/`), RISC-V kernels (`cpu_offload/`), board measurements (`board_power/RESULTS.md`) and the ResNet-18 builds (`paper_builds/`).

Left out: FINN build trees (`FINN_TMP`, `intermediate_models`, `stitched_ip`, Vivado projects), ONNX models, checkpoints,
datasets, Python environments, the cloned `finn-transformers` and `radioml-transformer` repositories, logs above 300 KB
and any file above 1 MB.

The Claude Code skill `skills/flowsparse-runbook/` (copy it or link it into `~/.claude/skills/`) explains where the raw
results are and how to analyse them; `skills/flowsparse-runbook/scripts/collect_results.py` puts all builds in one table.

The code is on the feature, fix and run branches of this fork; `run/paper-*` and `run/x*` are the merge branches the builds ran from.
