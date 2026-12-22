#!/bin/bash
cd '/mnt/data6/finn_plus_work/board_power/zcu104'
bash scripts/all.sh 'lenet_dx190' >> 'logs/chain_lenet_dx190.log' 2>&1 || echo "QUEUE: lenet_dx190 failed" >> logs/queue.log
bash scripts/all.sh 'lenet_dx190_null' >> 'logs/chain_lenet_dx190_null.log' 2>&1 || echo "QUEUE: lenet_dx190_null failed" >> logs/queue.log
bash scripts/all.sh 'lenet_dx10' >> 'logs/chain_lenet_dx10.log' 2>&1 || echo "QUEUE: lenet_dx10 failed" >> logs/queue.log
bash scripts/all.sh 'lenet_dx10_null' >> 'logs/chain_lenet_dx10_null.log' 2>&1 || echo "QUEUE: lenet_dx10_null failed" >> logs/queue.log
echo "QUEUE finished $(date '+%F %T')" >> logs/queue.log
