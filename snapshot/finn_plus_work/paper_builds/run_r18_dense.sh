#!/bin/bash
# ResNet-18 (CIFAR-100, W3A3), dense, on the U55C part: stitched IP and out-of-context synthesis.
# FIFOs sized by a throttled initial simulation without the search (fifosim_input_throttle,
# fifosim_minimize: false), from the run tree run/paper-resnet (short indices + throttled sizing).
# One worker: at most one Vivado process per build.
export FINN_WORKERS=1
/mnt/data6/finn_plus_work/paper_builds/run_build.sh /mnt/data6/finn_plus_work/paper_builds/r18_dense /mnt/data6/finn_plus_work/worktrees/paper-run
