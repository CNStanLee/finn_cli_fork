#!/bin/bash
# Refresh the copy of the experiment workspace on the snapshot branch of the fork (wip/flowsparse-snapshot, worktree
# worktrees/snapshot): scripts, build configs, reports and small logs only. Left out: FINN build trees, Vivado
# projects, models, checkpoints, datasets, environments, cloned repositories, files above 1 MB, logs above 300 KB.
# Hand-over notes (RESUME_*.md) stay local: they name private projects (paper drafts, their remotes).
# Only files changed since the last snapshot commit are copied; nothing is deleted from the snapshot. usage: ./make_snapshot.sh   (then review, commit and push in worktrees/snapshot)
set -e
SRC=/mnt/data6/finn_plus_work
DST=$SRC/worktrees/snapshot/snapshot/finn_plus_work
# only what changed since the last snapshot commit: the earlier snapshots chose what to keep of the older folders
SINCE=$(git -C "$SRC/worktrees/snapshot" log -1 --format=%cI)
LIST=$(mktemp)
( cd "$SRC" && find . \( -path ./worktrees -o -path ./envs -o -path ./tex -o -path ./FINN_TMP -o -path ./tmp -o -path ./scratch \
    -o -path ./finn-transformers -o -path ./radioml-transformer -o -path ./pre-commit-cache -o -path ./clava_cpu \
    -o -path ./cpu_offload/home -o -path ./cpu_offload/riscv/picorv32 -o -path ./cpu_offload/riscv/build/obj \
    -o -path ./orig_finn_r18/finn -o -path ./orig_finn_r18/check -o -path ./hgq/site -o -path ./hgq/pipcache \
    -o -name FINN_TMP -o -name 'tmp_*' -o -name intermediate_models -o -name stitched_ip -o -name viv -o -name .Xil \
    -o -name xsim.dir -o -name latency_sim -o -name node_modules -o -name __pycache__ -o -name .git \) -prune -o \
    -type f -newermt "$SINCE" -size -1024k \( -name '*.json' -o -name '*.log' -o -name '*.txt' -o -name '*.rpt' -o -name '*.yaml' \
    -o -name '*.yml' -o -name '*.py' -o -name '*.sh' -o -name '*.tcl' -o -name '*.csv' -o -name '*.md' \
    -o \( -path './cpu_offload/*' \( -name '*.js' -o -name '*.c' -o -name '*.cc' -o -name '*.h' -o -name '*.S' -o -name '*.ld' \
         -o -name '*.v' -o -name '*.vh' -o -name Dockerfile \) \) -o \( -path './orig_finn_r18/*' -name Dockerfile \) \) \
    ! -name '*.backup.log' ! -name 'RESUME_*.md' ! \( -name '*.log' -size +300k \) -print ) > "$LIST"
echo "changed since $SINCE: $(wc -l < "$LIST") files"
rsync -a --files-from="$LIST" "$SRC/" "$DST/"
rm -f "$LIST"
find "$DST" -name '*.log' -size +300k -delete
find "$DST" -type d -empty -delete
echo "snapshot refreshed: $(find "$DST" -type f | wc -l) files, $(du -sh "$DST" | cut -f1)"
