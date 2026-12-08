#!/bin/bash
# Start the dense control once the N:M fine-tuning (scope r18-ft) has finished.
while systemctl --user is-active --quiet r18-ft.scope; do sleep 30; done
exec /mnt/data6/finn_plus_work/accuracy/run_ft_dense.sh
