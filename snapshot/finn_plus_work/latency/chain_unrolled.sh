#!/bin/bash
# The four fully unrolled builds, one after the other.
cd /mnt/data6/finn_plus_work/latency
for m in jsc_w4w2a2 jsc_w4a4; do for v in ufifo unofifo; do ./run_build2.sh $m $v; done; done
echo done > chain_unrolled.done
