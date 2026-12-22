#!/bin/bash
B=/mnt/data6/finn_plus_work; L=$B/ablation/reorder
source $B/scratch/fx_env_reorder.sh
python -m pytest -q --no-header -p no:cacheprovider -n 2 tests/fpgadataflow/test_fpgadataflow_mvau.py -k "sfcsr" > $L/rtlsim_all.log 2>&1
echo "exit $? $(date "+%F %T")" >> $L/rtlsim_all.log
