#!/bin/bash
cd '/mnt/data6/finn_plus_work/board_power/zcu104'
bash scripts/all.sh 'rml_ours' >> 'logs/chain_rml_ours.log' 2>&1 || echo "QUEUE: rml_ours failed" >> logs/queue.log
bash scripts/all.sh 'rml_ours_null' >> 'logs/chain_rml_ours_null.log' 2>&1 || echo "QUEUE: rml_ours_null failed" >> logs/queue.log
bash scripts/all.sh 'rml_finn' >> 'logs/chain_rml_finn.log' 2>&1 || echo "QUEUE: rml_finn failed" >> logs/queue.log
bash scripts/all.sh 'rml_finn_null' >> 'logs/chain_rml_finn_null.log' 2>&1 || echo "QUEUE: rml_finn_null failed" >> logs/queue.log
echo "QUEUE finished $(date '+%F %T')" >> logs/queue.log
