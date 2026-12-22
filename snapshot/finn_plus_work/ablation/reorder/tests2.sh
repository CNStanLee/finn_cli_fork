#!/bin/bash
# 2026-12-18: second run after the fixes (empty sfcsr_reorder, testbench helper, FINN_RTLLIB for the stitched IP)
B=/mnt/data6/finn_plus_work; R=$B/worktrees/reorder; L=$B/ablation/reorder
source $B/scratch/fx_env_reorder.sh
echo "start $(date "+%F %T")" > $L/tests2.log
pre-commit run --files $(git diff --name-only) > $L/precommit2.log 2>&1
pre-commit run --files $(git diff --name-only) >> $L/precommit2.log 2>&1
echo "pre-commit exit $? $(date "+%F %T")" >> $L/tests2.log
python -m pytest -q --no-header -p no:cacheprovider -m "not vivado and not slow" -n 6 tests/util/test_sfcsr.py tests/util/test_lane_nm.py tests/fpgadataflow/test_mvau_sfcsr.py tests/fpgadataflow/test_specialize_sparse_mvau.py tests/fpgadataflow/test_specialize_da_unroll.py > $L/unit2.log 2>&1
echo "unit exit $? $(date "+%F %T"): $(tail -n 1 $L/unit2.log)" >> $L/tests2.log
python -m pytest -q --no-header -p no:cacheprovider -n 2 "tests/fpgadataflow/test_fpgadataflow_mvau.py::test_fpgadataflow_rtl_mvau_sfcsr_reorder[288x8_pe2_simd36_stride12]" "tests/fpgadataflow/test_fpgadataflow_mvau.py::test_fpgadataflow_rtl_mvau_sfcsr_short_index[48x8_pe4_simd2_INT4xINT3_1of4_stride6]" > $L/rtlsim2.log 2>&1
echo "rtlsim exit $? $(date "+%F %T"): $(tail -n 1 $L/rtlsim2.log)" >> $L/tests2.log
