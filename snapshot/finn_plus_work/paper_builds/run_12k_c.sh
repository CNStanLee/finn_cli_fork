#!/bin/bash
# X6b, second part (2026-12-17 13:30). run_12k.sh was stopped by its own memory limit in the place and route of r18_hybrid_12k (13:16, five cell syntheses at once, 36 GB).
# r18_hybrid_12k goes on from its stitched design: cell synthesis with bounded memory (presynth.sh, the 148 finished runs are kept), then place and route. Then r18_1of4_12k from the start (tree x36).
# usage: systemd-run --user --unit=r18-hybrid12 --collect -q -p MemoryMax=38G -p MemorySwapMax=0 -p OOMScoreAdjust=500 taskset -c 6-19 nice -n 19 <this file>
B=/mnt/data6/finn_plus_work
export CONDA_PREFIX=/home/changhong/anaconda3 CONDA_DEFAULT_ENV=base PATH="/home/changhong/anaconda3/bin:/home/changhong/anaconda3/condabin:$PATH"
cd $B/paper_builds; L=hybrid12.log
pnr() {
  $B/scratch/memgate.sh 25 true
  cp $1/build_ooc.yaml $1/build.yaml; echo "$(basename $1) place and route $(date "+%F %T")" >> $L
  ./presynth.sh $1 >> $L 2>&1 || { echo "$(basename $1): cell synthesis failed, no place and route" >> $L; return; }
  FINN_WORKERS=2 ./resume_ooc.sh $1 $2 >> $L 2>&1
  grep -q "^0 " $1/result.txt && echo "$(basename $1) done $(date "+%F %T")" >> $L || echo "$(basename $1): place and route failed $(date "+%F %T")" >> $L
}
echo "run_12k_c start $(date "+%F %T")" >> $L
pnr $PWD/r18_hybrid_12k $B/worktrees/x33
D=$PWD/r18_1of4_12k; echo "r18_1of4_12k waiting $(date "+%F %T")" >> $L
until [ "$(df --output=avail -BG /mnt/data6 | tail -1 | tr -dc 0-9)" -ge 48 ]; do sleep 120; done
$B/scratch/memgate.sh 25 true
echo "r18_1of4_12k stitching start $(date "+%F %T"), $(df --output=avail -BG /mnt/data6 | tail -1) free" >> $L
cp $D/build_stitch.yaml $D/build.yaml; FINN_WORKERS=3 ./run_build.sh $D $B/worktrees/x36 >> $L 2>&1; cp $D/result.txt $D/result_stitch.txt
grep -q "^0 " $D/result.txt || { echo "r18_1of4_12k: stitching failed, no place and route" >> $L; exit 1; }
pnr $D $B/worktrees/x36
