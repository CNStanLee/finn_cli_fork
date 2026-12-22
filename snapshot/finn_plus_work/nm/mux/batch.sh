#!/bin/bash
# batch.sh: all points of points.txt that have no result yet, three at a time
cd /mnt/data6/finn_plus_work/nm/mux || exit 1
source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1
one() { set -- $1; d=/mnt/data6/finn_plus_work/nm/mux/d/$1; [ -s $d/result.json ] && exit 0
	if [ "${10}" != 0 ]; then /home/changhong/anaconda3/bin/python mux_exp.py gen $d $2 $3 $4 $5 $6 $7 $8 $9 ${10}; else /home/changhong/anaconda3/bin/python mux_exp.py gen $d $2 $3 $4 $5 $6 $7 $8 $9; fi && ./run1.sh $d; }
export -f one
xargs -P 3 -d '\n' -I{} bash -c 'one "$@"' _ {} < points.txt
