#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21: when the 1k FPS build of the mixed LeNet-5 is done, make its ZCU104 package (lenet_mx1, lenet_mx1_null) after the running queue.
set -u
F=/mnt/data6/finn_plus_work/lenet_mx/full/mx1_1000; Z=/mnt/data6/finn_plus_work/board_power/zcu104; D=$Z/designs
while [ ! -f $F/result.txt ]; do systemctl --user is-active -q lenet-full || sleep 5; [ -f $F/result.txt ] || { systemctl --user is-active -q lenet-full || { echo "1k build ended without a result"; exit 1; }; }; sleep 30; done
grep -q '^0 ' $F/result.txt || { echo "1k build failed: $(cat $F/result.txt)"; exit 1; }
source /tools/Xilinx/Vivado/2022.2/settings64.sh >/dev/null 2>&1
mkdir -p $D/lenet_mx1 $D/lenet_mx1_null $Z/build/lenet_export
dcp=$(python3 -c "import json;print(json.load(open('$F/output/report/ooc_synth_and_timing.json'))['routed_dcp'])")
( cd $Z/build/lenet_export && vivado -mode batch -nojournal -log lenet_mx1_export.log -source $D/rml_common/export_netlist.tcl -tclargs $dcp $D/lenet_mx1/netlist > lenet_mx1_export.out 2>&1 )
grep -q '^NETLIST DONE' $Z/build/lenet_export/lenet_mx1_export.out || { echo "netlist export failed"; exit 1; }
( source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; export PYTHONPATH=/mnt/data6/finn_plus_work/worktrees/x42/src:/mnt/data6/finn_plus_work/worktrees/x42
  cd $D && python3 lenet_common/make_vectors.py lenet_mx1 $F /mnt/data6/finn_plus_work/lenet_mx/exp_mx1_9852 8 ) || { echo "vectors failed"; exit 1; }
cmp $D/lenet_mx1/in.mem $D/lenet_mx190/in.mem && cmp $D/lenet_mx1/out.mem $D/lenet_mx190/out.mem || { echo "vectors differ from lenet_mx190: check the stream widths"; exit 1; }
# frame interval 120001 and latency 163314 cycles in the build's RTL simulation; the self-test must see an output
sed -e 's/lenet_mx10\b/lenet_mx1/g' -e 's/^ID=.*/ID=LMC1/' -e 's/mx1_10000/mx1_1000/g' \
    -e 's/10k FPS target (first HGQ convolution unrolled as an adder graph, second convolution and the three lane-aligned 1:4 dense layers folded)/1k FPS target (all layers folded: both HGQ convolutions in dense MVUs, the three lane-aligned 1:4 dense layers in the sparse MVU)/g' \
    -e 's/^LATENCY=.*/LATENCY=163314/' -e 's/^SIM_ACTIVE_CYCLES=.*/SIM_ACTIVE_CYCLES=300000/' -e 's/^SIM_SELFTEST_CYCLES=.*/SIM_SELFTEST_CYCLES=180000/' \
    -e 's/^FRAMES_PER_MCYCLE=.*/FRAMES_PER_MCYCLE=83/' -e 's/one image every 19710 cycles/one image every 120001 cycles/' -e 's/i.e. 507 output beats/i.e. 83 output beats/' $D/lenet_mx10/design.cfg > $D/lenet_mx1/design.cfg
echo "PRESIM=0" >> $D/lenet_mx1/design.cfg
sed -e 's/lenet_mx10\b/lenet_mx1/g' -e 's/lenet_mx10_null/lenet_mx1_null/g' -e 's/^ID=.*/ID=LMCN/' -e 's/19710/120001/g' \
    -e 's/^SIM_ACTIVE_CYCLES=.*/SIM_ACTIVE_CYCLES=300000/' -e 's/^FRAMES_PER_MCYCLE=.*/FRAMES_PER_MCYCLE=83/' $D/lenet_mx10_null/design.cfg > $D/lenet_mx1_null/design.cfg
sed -e 's/@DESIGN@/lenet_mx1_null/' -e 's/@FRAME_IN@/784/' -e 's/@PERIOD@/120001/' -e 's/@OUT_PER_FRAME@/10/' -e 's/@OUT_GAP@/21/' $D/lenet_common/dut_wrap_null.sv.in > $D/lenet_mx1_null/dut_wrap_null.sv
grep -c 'mx10\b\|mx10_' $D/lenet_mx1/design.cfg $D/lenet_mx1_null/design.cfg $D/lenet_mx1_null/dut_wrap_null.sv
while systemctl --user is-active -q bpwr-zcu104-queue; do sleep 20; done
cd $Z && bash scripts/start.sh -q "lenet_mx1 lenet_mx1_null"
