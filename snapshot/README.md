# FlowSparse snapshot, 2026-12-08

A copy of the work outside the code branches, taken before a system switch. Nothing here is imported by FINN+.

| Folder | Contents | Source |
|---|---|---|
| `paper/` | CODES26 paper draft: LaTeX sources (`CODES26_v2/`), compiled PDF (`CODES26_v2.pdf`), change log (`CODES26_v2/CHANGES.md`) | `TMP_PAPER/` |
| `dev_notes/` | Plans, issue drafts, N:M handoff tools, progress-page scripts and data (`progress/make_data.py`, `progress/jobs.py`, `*.json`) | `dev_notes/` (excluded from git by `.git/info/exclude`) |
| `finn_plus_work/` | Experiment scripts, build configs (`build.yaml`, folding files), reports (`output/report/*.json`, `*.rpt`), accuracy logs (`log.json`, `result.txt`), watchdog | `/mnt/data6/finn_plus_work` |

Left out: FINN build trees (`FINN_TMP`, `intermediate_models`, `stitched_ip`, Vivado projects), ONNX models, checkpoints,
datasets, Python environments, the cloned `finn-transformers` and `radioml-transformer` repositories, logs above 300 KB
and any file above 1 MB.

The Claude Code skill `skills/flowsparse-runbook/` (copy it or link it into `~/.claude/skills/`) explains where the raw
results are and how to analyse them; `skills/flowsparse-runbook/scripts/collect_results.py` puts all builds in one table.

The code is on the feature, fix and run branches of this fork; `run/paper-*` are the merge branches the paper builds ran from.
