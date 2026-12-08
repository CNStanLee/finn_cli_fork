#!/bin/bash
# usage: sweep.sh LISTFILE   (one "name args..." per line), three trainings at a time
cd /mnt/data6/finn_plus_work/jsc
set +u; source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
export PYTHONPATH=/mnt/data6/prj/finn_cli_fork/src:/mnt/data6/prj/finn_cli_fork
one() { python train.py $@ > logs/$1.log 2>&1; python gen.py nets/$1.npz hw/cost_$1 --mode da --cost 2>/dev/null | tail -1 > nets/$1.cost.json; }
export -f one
mkdir -p logs
xargs -P 3 -L 1 bash -c 'one "$@"' _ < "$1"
echo done > "$1.done"
