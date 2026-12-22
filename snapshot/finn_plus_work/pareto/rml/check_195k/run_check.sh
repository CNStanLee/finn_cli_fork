#!/bin/bash
W=/mnt/data6/finn_plus_work/pareto/rml/check_195k; PERIOD=1280 MAXCYC=60000 bash $W/run_sim64.sh $W/srcs.txt $W/in64.mem $W/sim $W/rtl_paced1280.txt 2; date "+%F %T done"
