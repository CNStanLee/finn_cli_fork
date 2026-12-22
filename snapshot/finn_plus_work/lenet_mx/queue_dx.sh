#!/bin/bash
# Copyright (C) 2026, Changhong Li
# 2026-12-21: ZCU104 packages of the dense 4-bit LeNet-5 (full_dense/mxd_*, default flow of FINN+), the counterparts of lenet_mx190 and lenet_mx10,
# in the same harness with the same images: lenet_dx190, lenet_dx10 and their null builds.
set -u
Z=/mnt/data6/finn_plus_work/board_power/zcu104; D=$Z/designs
source /tools/Xilinx/Vivado/2022.2/settings64.sh >/dev/null 2>&1
mkdir -p $Z/build/lenet_export
prep() {   # <design> <build folder> <counterpart> <ID> <ID of the null build> <interval> <latency> <beats per Mcycle> <target text> <simulated cycles> <cycles of the self-test, more than the latency>
  local N=$1 F=/mnt/data6/finn_plus_work/lenet_mx/full_dense/$2 C=$3
  grep -q '^0 ' $F/result.txt || { echo "$2: no finished build"; return 1; }
  mkdir -p $D/$N $D/${N}_null
  local dcp; dcp=$(python3 -c "import json;print(json.load(open('$F/output/report/ooc_synth_and_timing.json'))['routed_dcp'])")
  ( cd $Z/build/lenet_export && vivado -mode batch -nojournal -log ${N}_export.log -source $D/rml_common/export_netlist.tcl -tclargs $dcp $D/$N/netlist > ${N}_export.out 2>&1 )
  grep -q '^NETLIST DONE' $Z/build/lenet_export/${N}_export.out || { echo "$N: netlist export failed"; return 1; }
  ( source /mnt/data6/finn_plus_work/env.sh >/dev/null 2>&1; export PYTHONPATH=/mnt/data6/finn_plus_work/worktrees/x42/src:/mnt/data6/finn_plus_work/worktrees/x42
    cd $D && python3 lenet_common/make_vectors.py $N $F /mnt/data6/finn_plus_work/lenet_mx/exp_dense 8 ) || { echo "$N: vectors failed"; return 1; }
  N=$N C=$C ID=$4 IDN=$5 PER=$6 LAT=$7 FPM=$8 TXT=$9 ACT=${10} SELF=${11} F=$F D=$D python3 - <<'PY' || { echo "$N: configuration failed"; return 1; }
import json, os, re
e = os.environ; D, N, C = e["D"], e["N"], e["C"]; v = json.load(open(f"{D}/{N}/vectors.json"))
def cfg(src, dst, upd, note=None):
    o = []
    for l in open(src).read().splitlines():
        k = l.split("=", 1)[0]
        if l.startswith("#"): continue
        o.append(f"{k}={upd[k]}" if k in upd else l)
    open(dst, "w").write("\n".join(o) + "\nPRESIM=0\n")
d = dict(NAME=N, ID=e["ID"], IN_W=v["IN_W"], OUT_W=v["OUT_W"], N_IN=v["N_IN"], N_OUT=v["N_OUT"], LATENCY=e["LAT"], FRAMES_PER_MCYCLE=e["FPM"], SIM_ACTIVE_CYCLES=e["ACT"], SIM_SELFTEST_CYCLES=e["SELF"],
         DESCRIPTION=f"LeNet-5 dense, 4-bit weights, {e['TXT']} FPS target, default flow of FINN+ without sparse units or adder graphs; OOC-implemented stitched IP ({e['F'].split('finn_plus_work/')[1]}), AXI-stream {v['IN_W']}-bit {v['in_dtype']} pixel in / {v['OUT_W']}-bit {v['out_dtype']} class accumulator out, one frame = 784 input beats and 10 output beats",
         CHECK_NOTE=f"Stimulus: the first 8 MNIST test images, cycled, as the integers of the first quantiser of the dense network (lenet_mx/export_finn.py, exp_dense/board_input.npy), one pixel per {v['IN_W']}-bit beat in row-major order, 784 beats per image. Expected: the 10 class accumulators of each image ({v['out_dtype']}, class 0 first) from the exact integer network of the dense checkpoint hgq/runs/MXD/ep25-acc0.9890-ebops2732570.keras (equal to the Keras model on all 10000 test images; the exported FINN model equals it on 200 images; the stitched-IP RTL simulation of the build equals it on its verification image).\\nThe bitstream contains the out-of-context implementation of the IP by FINN (netlist of finn_design_routed.dcp), the design of the OOC resource and timing figures; the harness simulations run on that netlist.\\nThroughput: one image every {e['PER']} cycles in the RTL simulation of the build, i.e. {e['FPM']} output beats (10 per image) per million cycles in a long ACT phase.")
assert v["in_beats_per_frame"] == 784 and v["out_beats_per_frame"] == 10, v
cfg(f"{D}/{C}/design.cfg", f"{D}/{N}/design.cfg", d)
n = dict(NAME=N + "_null", ID=e["IDN"], IN_W=v["IN_W"], OUT_W=v["OUT_W"], N_IN=v["N_IN"], N_OUT=v["N_OUT"], NULL_OF=N, IN_MEM=f"../{N}/in.mem", EXP_MEM=f"../{N}/out.mem", FRAMES_PER_MCYCLE=e["FPM"],
         DESCRIPTION=f"Null harness for {N} (framed: 784 input beats, 10 output beats per frame, one frame every {e['PER']} cycles)")
cfg(f"{D}/{C}_null/design.cfg", f"{D}/{N}_null/design.cfg", n)
s = open(f"{D}/{C}_null/dut_wrap_null.sv").read(); assert f"PERIOD        = {e['PER']};" in s, "period of the null design"
open(f"{D}/{N}_null/dut_wrap_null.sv", "w").write(s.replace(C + "_null", N + "_null").replace(C, N))
PY
  grep -E '^(NAME|ID|IN_W|OUT_W|LATENCY|N_IN|N_OUT|FRAMES|SIM_|NULL)' $D/$N/design.cfg $D/${N}_null/design.cfg | sed "s#$D/##"
}
prep lenet_dx190 mxd_190000 lenet_mx190 LDA1 LDAN 1025 4091 9756 190,000 20000 8000 || exit 1
prep lenet_dx10 mxd_10000 lenet_mx10 LDT1 LDTN 19710 45424 507 10,000 240000 70000 || exit 1
cd $Z && bash scripts/start.sh -q "lenet_dx190 lenet_dx190_null lenet_dx10 lenet_dx10_null"
