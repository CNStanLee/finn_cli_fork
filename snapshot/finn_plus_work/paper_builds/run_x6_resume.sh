#!/bin/bash
# 2026-12-17: r18_hls_6k again from the stitching on. The first run ended at 02:45:54 because scratch/mem_guard.sh had frozen it right after step_create_stitched_ip began: wait_for_file (5 s, wall clock)
# was over when it was thawed. Layer generation and FIFO sizing (18,906 s, of which some 21 min frozen) are kept. Unit name x6-r18 as before: run_hybrid12.sh waits for it.
# usage: systemd-run --user --unit=x6-r18 --collect -q -p MemoryMax=38G -p MemorySwapMax=0 taskset -c 6-19 nice -n 19 ./run_x6_resume.sh
B=/mnt/data6/finn_plus_work
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH" FINN_WORKERS=2
cd $B/paper_builds; echo "r18_hls_6k resumed from step_create_stitched_ip $(date "+%F %T")" >> x6.log
./resume_stitch.sh $PWD/r18_hls_6k $B/worktrees/x6-r18 >> x6.log 2>&1
echo "x6 resume done $(date "+%F %T")" >> x6.log
