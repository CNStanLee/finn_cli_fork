#!/bin/bash
# 2026-12-18: tests of the input reordering of the sparse MVU (branch feature/sfcsr-reorder, worktree worktrees/reorder)
B=/mnt/data6/finn_plus_work; R=$B/worktrees/reorder; L=$B/ablation/reorder
source $B/scratch/fx_env_reorder.sh
echo "start $(date "+%F %T")" > $L/tests.log
python -m pytest -q --no-header -p no:cacheprovider -m "not vivado and not slow" -n 6 tests/util/test_sfcsr.py tests/util/test_lane_nm.py tests/fpgadataflow/test_mvau_sfcsr.py tests/fpgadataflow/test_specialize_sparse_mvau.py tests/fpgadataflow/test_specialize_da_unroll.py > $L/unit.log 2>&1
echo "unit exit $? $(date "+%F %T"): $(tail -n 1 $L/unit.log)" >> $L/tests.log
mkdir -p $L/tb; cd $L/tb
{ xvlog -sv $R/finn-rtllib/mvu_sfcsr/mvu_sfcsr_axi.sv $R/finn-rtllib/mvu_sfcsr/tb/mvu_sfcsr_axi_tb.sv && xelab mvu_sfcsr_axi_tb -s sim && xsim sim -R; } > $L/tb.log 2>&1
echo "tb exit $? $(date "+%F %T"): $(grep -h "PASS\|FAIL" $L/tb.log | tail -n 1)" >> $L/tests.log
cd $R
python -m pytest -q --no-header -p no:cacheprovider -n 4 tests/fpgadataflow/test_fpgadataflow_mvau.py -k "sfcsr_reorder or sfcsr_short_index" > $L/rtlsim.log 2>&1
echo "rtlsim exit $? $(date "+%F %T"): $(tail -n 1 $L/rtlsim.log)" >> $L/tests.log
pre-commit run --files $(git diff --name-only) > $L/precommit.log 2>&1
echo "pre-commit exit $? $(date "+%F %T")" >> $L/tests.log
