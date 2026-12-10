#!/bin/bash
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PLATFORM_REPO_PATHS=/mnt/data6/xilinx_platforms; unset XILINX_XRT
cd /mnt/data6/finn_plus_work/paper_builds/r18_null_u55c/link
start=$(date +%s)
v++ --target hw --platform xilinx_u55c_gen3x16_xdma_3_202210_1 --link StreamingDataflowPartition_0.xo StreamingDataflowPartition_2.xo --config config.txt --optimize 0 --report_level estimate --save-temps --kernel_frequency 200 --jobs 4 > ../console.log 2>&1
rc=$?
echo "$rc $(( $(date +%s) - start ))" > ../result.txt
