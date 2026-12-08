#!/bin/bash
# usage: batch.sh <list> <parallel jobs>   -- generate, simulate and synthesize each configuration
set +u
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
cd /mnt/data6/finn_plus_work/nm
one() {
  set -- $1
  python gen.py cfg/$1 $2 $3 $4 $5 $6 $7 $8 --ram $9 > /dev/null || { echo "$1: generation failed"; return; }
  sim=$(./sim.sh cfg/$1 | head -1)
  echo "$1: $sim | $(./synth.sh cfg/$1)"
}
export -f one
xargs -P "$2" -d '\n' -I{} bash -c 'one "$1"' _ {} < "$1"
echo "batch done"
