#!/bin/bash
# usage: run2.sh OUT_DIR [rml_nm.py options]   writes OUT_DIR/console.log and OUT_DIR/result.txt ("<exit> <seconds>")
out=$1; shift
mkdir -p $out
start=$(date +%s)
/home/changhong/anaconda3/envs/py312brevitas/bin/python /mnt/data6/finn_plus_work/accuracy/rml/rml_nm2.py $out "$@" > $out/console.log 2>&1
echo "$? $(( $(date +%s) - start ))" > $out/result.txt
