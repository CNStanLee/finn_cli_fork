#!/bin/bash
# run_sim.sh <design> [evidence_dir] : xsim simulations for one package.   (FCLK_MHZ=450 overrides the clock;
# ONLY="real neg" runs a subset; KEEP_SIM=1 keeps the scratch directory build/<design>/sim)
#   real      harness + the design (or the null stub) in the delivered configuration, 3 rounds:
#             frame / cycle / mismatch counters against the testbench's own counts
#   <extra>   SIM_EXTRA of design.cfg, e.g. real2000: the same with designs/<design>/in2000.mem / out2000.mem
#   neg       negative test: one bit of one expected beat corrupted -> the mismatch counter must count exactly the
#             frames that used it (not for null builds: there the checker compares the expected data with itself)
#   stream, restart, restart_neg   harness alone with toy designs: ready/valid with random back-pressure; self-running
#             design that restarts its output sequence (with and without the exp_restart hook)
#   clkgen    MMCM + gating buffer with the Xilinx primitive models: frequency, glitch-free asynchronous gating
#   postroute the complete placed-and-routed PL netlist (scripts/write_netlists.tcl), PS8 replaced by a stub
# Run it inside the chain service (scripts/start.sh) or through scripts/job.sh. Logs go to the evidence directory.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DESIGN=${1:?design}
EVID=${2:-$ROOT/$DESIGN/evidence}
WORK=$ROOT/build/$DESIGN/sim${SIM_TAG:-}
rm -rf "$WORK"; mkdir -p "$WORK" "$EVID"
python3 "$ROOT/scripts/gen_cfg.py" "$DESIGN" "$WORK/cfg" "${FCLK_MHZ:-}" > /dev/null
source "$WORK/cfg/cfg.sh"
source /tools/Xilinx/Vivado/2022.2/settings64.sh
H=$ROOT/harness
DD=$ROOT/designs/$DESIGN
PKG=$WORK/cfg/pwr_cfg_pkg.sv

# negative test: flip one bit of expected beat BAD_IDX; the bit must be a live output bit (not constant over the ROM)
BAD_IDX=$(( CFG_N_OUT > 100 ? 100 : CFG_N_OUT / 2 ))
BAD_BIT=$(python3 - "$CFG_EXP_MEM" "$WORK/out_bad.mem" $BAD_IDX $CFG_OUT_W <<'PY'
import sys
src, dst, idx, w = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
v = [int(s, 16) for s in open(src).read().split()]
live = [b for b in range(w) if len({(e >> b) & 1 for e in v}) > 1] or [0]
bit = live[len(live) // 2]
v[idx] ^= 1 << bit
open(dst, "w").write("".join(f"{e:0{(w + 3) // 4}x}\n" for e in v))
print(bit)
PY
)
echo "negative test: expected beat $BAD_IDX, bit $BAD_BIT flipped"

prj_lines() {  # source files -> xvlog project lines (headers only add their directory to the include path)
	local inc="" f
	for f in "$@"; do case $f in *.vh|*.svh) inc="$inc -i $(dirname "$f")";; esac; done
	for f in "$@"; do
		case $f in
		*.vh|*.svh) ;;
		*.sv) echo "sv work $f$inc";;
		*)    echo "verilog work $f$inc";;
		esac
	done
}

run() {  # scenario in_w out_w latency n_in n_out in_file exp_file bad_idx mode use_restart null exp_frames active selftest files...
	local sc=$1 iw=$2 ow=$3 lat=$4 nin=$5 nout=$6 inf=$7 expf=$8 bad=$9 mode=${10} restart=${11} null=${12} expfr=${13} act=${14} self=${15}; shift 15
	local d=$WORK/$sc; mkdir -p "$d"
	cat > "$d/tb_cfg.sv" <<SV
package tb_cfg;
	localparam string        SCENARIO = "$sc";
	localparam int unsigned  IN_W = $iw;
	localparam int unsigned  OUT_W = $ow;
	localparam int unsigned  LATENCY = $lat;
	localparam int unsigned  N_IN = $nin;
	localparam int unsigned  N_OUT = $nout;
	localparam               IN_FILE = "$inf";
	localparam               EXP_FILE = "$expf";
	localparam int           BAD_IDX = $bad;
	localparam int unsigned  MODE = $mode;          // 0 free-running pipeline, 1 ready/valid, 2 self-running
	localparam bit           USE_RESTART = $restart;
	localparam bit           NULL_MODE = $null;
	localparam int unsigned  EXP_FRAMES_PER_ROUND = $expfr;   // 0: not checked
	localparam int unsigned  ROUNDS = 3;
	localparam int unsigned  ACTIVE_CYCLES = $act;
	localparam int unsigned  SELFTEST_CYCLES = $self;
	localparam real          CLK_PERIOD_NS = 2.0;
endpackage : tb_cfg
SV
	{
		echo "sv work $d/tb_cfg.sv"
		echo "sv work $PKG"
		for f in "$H/pwr_sync.sv" "$H/pwr_vdelay.sv" "$H/pwr_harness.sv" "$H/sim/tb_harness.sv"; do echo "sv work $f"; done
		prj_lines "$@"
	} > "$d/sim.prj"
	# SIM_LIBS of design.cfg (empty for the packages built before it existed: the same command as then)
	local xl="" l
	if [ -n "${CFG_SIM_LIBS:-}" ]; then
		echo "verilog work $XILINX_VIVADO/data/verilog/src/glbl.v" >> "$d/sim.prj"
		xl="work.glbl"; for l in $CFG_SIM_LIBS; do xl="$xl -L $l"; done
	fi
	( cd "$d" && xvlog --relax -prj sim.prj > xvlog.log 2>&1 \
	  && xelab tb_harness $xl --relax -L unisims_ver -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 \
	  && xsim tbsim -R > xsim.log 2>&1 ) || { echo "SIM $sc: tool failure"; tail -n 20 "$d"/x*.log; }
	grep -E "^(TB_CONFIG|SELFTEST|C,|RESULT|TB_ERROR)" "$d/xsim.log" > "$EVID/sim_$sc.log" || true
	grep -E "^RESULT" "$d/xsim.log" || echo "SIM $sc: no RESULT line"
}

run_clkgen() {  # the clock generator with the Xilinx primitive models (MMCM, gating buffer)
	local d=$WORK/clkgen; mkdir -p "$d"
	{
		echo "sv work $PKG"
		echo "sv work $H/pwr_clkgen.sv"
		echo "sv work $H/sim/tb_clkgen.sv"
		echo "verilog work $XILINX_VIVADO/data/verilog/src/glbl.v"
	} > "$d/sim.prj"
	( cd "$d" && xvlog --relax -prj sim.prj > xvlog.log 2>&1 \
	  && xelab tb_clkgen glbl --relax -L unisims_ver -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 \
	  && xsim tbsim -R > xsim.log 2>&1 ) || { echo "SIM clkgen: tool failure"; tail -n 20 "$d"/x*.log; }
	grep -E "^(MMCM locked|running|edges=|RESULT|TB_ERROR|Warning|Error)" "$d/xsim.log" > "$EVID/sim_clkgen.log" || true
	grep -E "^RESULT" "$d/xsim.log" || echo "SIM clkgen: no RESULT line"
}

run_postroute() {  # the whole placed-and-routed PL netlist (scripts/write_netlists.tcl), PS8 replaced by a stub
	local d=$WORK/postroute nl=$ROOT/build/$DESIGN/netlist/pwr_board_top_funcsim.v; mkdir -p "$d"
	python3 - "$XILINX_VIVADO/data/verilog/src/unisims/PS8.v" "$d/ps8_stub.v" <<'PY'
import re, sys
src = open(sys.argv[1]).read()
head = src[src.index("module PS8"):]
head = head[:head.index(");") + 2]
head = re.sub(r"`ifdef XIL_TIMING.*?`endif\s*", "", head, flags=re.S)      # no parameters in the stub
open(sys.argv[2], "w").write("""// generated: PS8 simulation stub with the port list of the Xilinx model.
// Only the PL clock and the EMIO GPIO outputs are driven (by the testbench); every other output floats.
`timescale 1ns / 1ps
""" + head + """
	reg [3:0]   tb_plclk  = 4'b0;
	reg [95:0]  tb_gpio_o = 96'b0;
	assign PLCLK     = tb_plclk;
	assign EMIOGPIOO = tb_gpio_o;
endmodule
""")
PY
	cat > "$d/tb_cfg.sv" <<SV
package tb_cfg;
	localparam string        SCENARIO = "postroute";
	localparam int unsigned  IN_W = $CFG_IN_W;
	localparam int unsigned  OUT_W = $CFG_OUT_W;
	localparam int unsigned  LATENCY = $CFG_LATENCY;
	localparam int unsigned  N_IN = $CFG_N_IN;
	localparam int unsigned  N_OUT = $CFG_N_OUT;
	localparam int unsigned  ROUNDS = 3;
	localparam int unsigned  ACTIVE_CYCLES = $CFG_SIM_POST_ACTIVE;
	localparam int unsigned  SELFTEST_CYCLES = $CFG_SIM_SELFTEST;
	localparam real          CLK_PERIOD_NS = 1.0e6 / $CFG_FCLK_KHZ;
	localparam bit           ONE_FRAME_PER_CYCLE = $CFG_MODE == 0;
endpackage : tb_cfg
SV
	{
		echo "sv work $d/tb_cfg.sv"
		echo "verilog work $d/ps8_stub.v"
		echo "verilog work $nl"
		echo "sv work $H/sim/tb_postroute.sv"
	} > "$d/sim.prj"
	( cd "$d" && xvlog --relax -prj sim.prj > xvlog.log 2>&1 \
	  && xelab tb_postroute glbl --relax -L work -L unisims_ver -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 \
	  && xsim tbsim -R > xsim.log 2>&1 ) || { echo "SIM postroute: tool failure"; tail -n 20 "$d"/x*.log; }
	{ echo "netlist: $nl ($(sha256sum < "$nl" | cut -c1-16)..., $(date -r "$nl" '+%F %T'))"
	  grep -E "^(TB_CONFIG|design id|MMCM locked|SELFTEST|C,|RESULT|TB_ERROR)" "$d/xsim.log"; } > "$EVID/sim_postroute.log" || true
	grep -E "^RESULT" "$d/xsim.log" || echo "SIM postroute: no RESULT line"
}

want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }

A=$CFG_SIM_ACTIVE; S=$CFG_SIM_SELFTEST
want real && run real $CFG_IN_W $CFG_OUT_W $CFG_LATENCY $CFG_N_IN $CFG_N_OUT "$CFG_IN_MEM" "$CFG_EXP_MEM" -1 $CFG_MODE 1 $CFG_NULL 0 $A $S $CFG_DUT_FILES
for x in $CFG_SIM_EXTRA; do
	n=${x#real}
	want "$x" && run "$x" $CFG_IN_W $CFG_OUT_W $CFG_LATENCY $n $n "$DD/in$n.mem" "$DD/out$n.mem" -1 $CFG_MODE 1 $CFG_NULL 0 $A $S $CFG_DUT_FILES
done
if [ "$CFG_NULL" = 0 ]; then
	want neg && run neg $CFG_IN_W $CFG_OUT_W $CFG_LATENCY $CFG_N_IN $CFG_N_OUT "$CFG_IN_MEM" "$WORK/out_bad.mem" $BAD_IDX $CFG_MODE 1 0 0 $A $S $CFG_DUT_FILES
	# harness alone with toy designs (the same for every package)
	python3 -c "open('$WORK/seq128.mem','w').write(''.join(f'{(i * 0x9E3779B97F4A7C15F39CC0605CEDC835) % 2**128:032x}\\n' for i in range(256)))"
	python3 -c "open('$WORK/seq32.mem','w').write(''.join(f'{i:08x}\\n' for i in range(256)))"
	want stream      && run stream      128 128 200 256 256 "$WORK/seq128.mem" "$WORK/seq128.mem" -1 1 0 0 0   1000 300 "$H/sim/dut_wrap_stream_test.sv"
	want restart     && run restart     32 32 20 256 256 "$WORK/seq32.mem" "$WORK/seq32.mem" -1 2 1 0 333 1000 300 "$H/sim/dut_wrap_restart_test.sv"
	want restart_neg && run restart_neg 32 32 20 256 256 "$WORK/seq32.mem" "$WORK/seq32.mem" -1 2 0 0 333 1000 300 "$H/sim/dut_wrap_restart_test.sv"
fi
want clkgen && run_clkgen
if want postroute && [ "$CFG_POSTROUTE" = 1 ] && [ -f "$ROOT/build/$DESIGN/netlist/pwr_board_top_funcsim.v" ]; then run_postroute; fi

if [ -z "${ONLY:-}" ]; then   # summary of a complete run
	{
		echo "xsim simulations of the board-power harness, design $DESIGN, $(date '+%F %T'), $(xsim --version 2>/dev/null | head -1)"
		echo "DUT clock in the clkgen / postroute scenarios: $CFG_FCLK_KHZ kHz"
		[ "$CFG_NULL" = 0 ] && echo "negative test (neg): expected beat $BAD_IDX of $CFG_N_OUT, bit $BAD_BIT flipped in a copy of $(basename "$CFG_EXP_MEM")"
		echo "sources:"
		( cd "$ROOT" && sha256sum harness/*.sv harness/sim/*.sv "$CFG_IN_MEM" "$CFG_EXP_MEM" $(for f in $CFG_DUT_FILES; do case $f in "$ROOT"/*) echo "$f";; esac; done) | sed "s|$ROOT/||; s/^/  /" )
		echo "results:"
		grep -h "^RESULT" "$EVID"/sim_*.log | sed 's/^/  /'
	} > "$EVID/sim_summary.txt"
fi
if [ "${KEEP_SIM:-0}" != 1 ]; then rm -rf "$WORK"; fi
echo "simulation logs: $EVID/sim_*.log"
