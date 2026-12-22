#!/bin/bash
# Refresh the copy of the experiment workspace on the snapshot branch of the fork (wip/flowsparse-snapshot, worktree
# worktrees/snapshot): scripts, build configs, reports and small logs only. Left out: FINN build trees, Vivado
# projects, models, checkpoints, datasets, environments, cloned repositories, files above 1 MB, logs above 300 KB,
# files that a tool writes and nobody reads (xelab.log, psu_init.tcl, the logs of the small builds of a sweep, whose reports are kept).
# The fork is public. What must stay private is listed in the local folder private/: snapshot.paths (folders left out), snapshot.sed (names replaced
# in the copies) and snapshot.grep (the same names, to find the files). Hand-over notes (RESUME_*.md, state*.md) stay local as well.
# Only files changed since the last snapshot commit are copied; nothing is deleted from the snapshot.
# usage: ./make_snapshot.sh   (then review, git add -Af snapshot, commit and push in worktrees/snapshot; .gitignore hides logs, so -f)
set -e
SRC=/mnt/data6/finn_plus_work
DST=$SRC/worktrees/snapshot/snapshot/finn_plus_work
for f in paths sed grep; do [ -s "$SRC/private/snapshot.$f" ] || { echo "private/snapshot.$f is missing"; exit 1; }; done
PRIV=(); while read -r p; do [ -n "$p" ] && PRIV+=(-o -path "$p"); done < "$SRC/private/snapshot.paths"
# only what changed since the last snapshot commit: the earlier snapshots chose what to keep of the older folders
SINCE=$(git -C "$SRC/worktrees/snapshot" log -1 --format=%cI)
LIST=$(mktemp)
( cd "$SRC" && find . \( -path ./worktrees -o -path ./envs -o -path ./tex -o -path ./FINN_TMP -o -path ./tmp -o -path ./scratch \
    -o -path ./finn-transformers -o -path ./radioml-transformer -o -path ./pre-commit-cache -o -path ./clava_cpu \
    -o -path ./cpu_offload/home -o -path ./cpu_offload/riscv/picorv32 -o -path ./cpu_offload/riscv/build/obj \
    -o -path ./orig_finn_r18/finn -o -path ./orig_finn_r18/check -o -path ./hgq/site -o -path ./hgq/pipcache "${PRIV[@]}" \
    -o -name FINN_TMP -o -name 'tmp_*' -o -name intermediate_models -o -name stitched_ip -o -name viv -o -name .Xil \
    -o -name xsim.dir -o -name latency_sim -o -name node_modules -o -name __pycache__ -o -name .git \) -prune -o \
    -type f -newermt "$SINCE" -size -1024k \( -name '*.json' -o -name '*.log' -o -name '*.txt' -o -name '*.rpt' -o -name '*.yaml' \
    -o -name '*.yml' -o -name '*.py' -o -name '*.sh' -o -name '*.tcl' -o -name '*.csv' -o -name '*.md' \
    -o \( -path './cpu_offload/*' \( -name '*.js' -o -name '*.c' -o -name '*.cc' -o -name '*.h' -o -name '*.S' -o -name '*.ld' \
         -o -name '*.v' -o -name '*.vh' -o -name Dockerfile \) \) -o \( -path './orig_finn_r18/*' -name Dockerfile \) \) \
    ! -name '*.backup.log' ! -name 'RESUME_*.md' ! -path './skills/*/references/state*.md' ! \( -name '*.log' -size +300k \) \
    ! \( -name '*.log' \( -path './ablation/*/*/*' -o -path './ladder/*/*/*' -o -path './hgq/*/*/*' -o -path './nm/*/*/*' -o -path './jsc/hw/*' \) \) \
    ! -name psu_init.tcl ! -name xelab.log ! -name xvlog.log ! -name 'LICENSE.GPL*' ! -name 'da_native*.h' ! -name dense.h \
    ! -name estimate_layer_config_alternatives.json ! -name qor_node_features.json ! -name template_specialize_layers_config.json \
    ! -name make_project.tcl ! -name srcs.txt ! -name all_verilog_srcs.txt ! -name 'finn_design_*.tcl' ! -name 'hosttest_example_output*' -print ) > "$LIST"
echo "changed since $SINCE: $(wc -l < "$LIST") files"
rsync -a --files-from="$LIST" "$SRC/" "$DST/"
( cd "$DST" && tr '\n' '\0' < "$LIST" | xargs -0 grep -IlaE -f "$SRC/private/snapshot.grep" 2>/dev/null | tr '\n' '\0' | xargs -0 -r sed -i -E -f "$SRC/private/snapshot.sed" )
left=$( cd "$DST" && tr '\n' '\0' < "$LIST" | xargs -0 grep -IlaE -f "$SRC/private/snapshot.grep" 2>/dev/null | wc -l )
rm -f "$LIST"
find "$DST" -name '*.log' -size +300k -delete
find "$DST" -type d -empty -delete
echo "snapshot refreshed: $(find "$DST" -type f | wc -l) files, $(du -sh "$DST" | cut -f1); files that still hold a private name: $left"
