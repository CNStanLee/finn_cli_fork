#!/bin/bash
# Frees the temp folders of finished FINN builds whose results are in the paper (2026-12-08).
# Per build, deletes from FINN_TMP: code_gen_ipgen_* (HLS projects), rtlsim_* (node simulations), every
# vivado_stitch_proj_* without finn_design_routed.dcp (per-node simulation projects), and the subfolders of the
# main stitch project. Keeps: top-level files of the main stitch project (routed DCP, ooc_*.rpt, logs, tcl),
# simulation_results_*, simulation_logfiles, fifo_results, and everything outside FINN_TMP (output/, logs).
# Every deleted path is listed in the manifest.
manifest=/mnt/data6/finn_plus_work/CLEANUP_2026-12-08.txt
builds=(
  /mnt/data6/finn_plus_work/pareto/rml/build_dense
  /mnt/data6/finn_plus_work/pareto/rml/build_1of4
  /mnt/data6/finn_plus_work/pareto/rml/build_1of4_ft
  /mnt/data6/finn_plus_work/paper_builds/r18_dense
  /mnt/data6/finn_plus_work/paper_builds/r18_dense_rtl
  /mnt/data6/finn_plus_work/paper_builds/mnv1_dense
  /mnt/data6/finn_plus_work/paper_builds/r18_1of4_ft
  /mnt/data6/finn_plus_work/paper_builds/r18_1of4
  /mnt/data6/finn_plus_work/paper_builds/mnv1_1of4
)
echo "# $(date '+%F %T') cleanup of finished builds; df before: $(df -h /mnt/data6 | tail -1)" >> "$manifest"
for b in "${builds[@]}"; do
  t="$b/FINN_TMP"
  [ -f "$b/result.txt" ] && [ "$(cut -d' ' -f1 "$b/result.txt")" = 0 ] || { echo "skip $b (no successful result)" >> "$manifest"; continue; }
  dcp=$(ls "$t"/vivado_stitch_proj_*/finn_design_routed.dcp 2>/dev/null)
  [ "$(echo "$dcp" | grep -c .)" = 1 ] || { echo "skip $b (routed DCP count != 1)" >> "$manifest"; continue; }
  main=$(dirname "$dcp")
  before=$(du -sm "$b" | cut -f1)
  for p in "$t"/code_gen_ipgen_* "$t"/rtlsim_*; do
    [ -e "$p" ] && echo "$p" >> "$manifest" && rm -rf -- "$p"
  done
  for p in "$t"/vivado_stitch_proj_*; do
    [ "$p" = "$main" ] && continue
    echo "$p" >> "$manifest" && rm -rf -- "$p"
  done
  for p in "$main"/* "$main"/.[!.]*; do
    [ -d "$p" ] && echo "$p" >> "$manifest" && rm -rf -- "$p"
  done
  echo "done $b: ${before}M -> $(du -sm "$b" | cut -f1)M, kept $dcp" >> "$manifest"
done
for c in /mnt/data6/finn_plus_work/pip_cache /mnt/data6/finn_plus_work/tex/conda_pkgs; do
  echo "cache $c ($(du -sm "$c" | cut -f1)M)" >> "$manifest" && rm -rf -- "$c"
done
echo "# $(date '+%F %T') df after: $(df -h /mnt/data6 | tail -1)" >> "$manifest"
