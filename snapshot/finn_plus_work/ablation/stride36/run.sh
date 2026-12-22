#!/bin/bash
# one estimate after the other, tree x36 (read only), about 4 minutes each
cd /mnt/data6/finn_plus_work/ablation/stride36
for d in est_nm_s12 est_nm_s36 est_mix_s36 est_mix_s12; do FINN_WORKERS=2 ../../paper_builds/run_build.sh $PWD/$d@12000 /mnt/data6/finn_plus_work/worktrees/x36 >> run.log 2>&1; done
