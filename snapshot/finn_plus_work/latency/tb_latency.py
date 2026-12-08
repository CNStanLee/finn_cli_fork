"""Simulate a stitched FINN design (finn_design_wrapper) with xsim and measure its latency.

usage: tb_latency.py BUILD_OUTPUT_DIR
Latency: clock edges from the handshake of an input word to the handshake of its output
word, design idle before, output always ready. Then 64 words back to back: output interval.
"""
import re
import subprocess
import sys
from pathlib import Path

build = Path(sys.argv[1]).resolve()
FIN = int(sys.argv[2]) if len(sys.argv) > 2 else 1   # input words per frame
FOUT = int(sys.argv[3]) if len(sys.argv) > 3 else 1  # output words per frame
work = build / "latency_sim"
work.mkdir(exist_ok=True)
srcs = [s for s in (build / "stitched_ip" / "all_verilog_srcs.txt").read_text().split() if s]
wrapper = next(s for s in srcs if s.endswith("finn_design_wrapper.v"))
text = Path(wrapper).read_text()
iw = int(re.search(r"input \[(\d+):0\]s_axis_0_tdata", text).group(1)) + 1
ow = int(re.search(r"output \[(\d+):0\]m_axis_0_tdata", text).group(1)) + 1
finish = "sim_finish" in text
design = Path(next(s for s in srcs if s.endswith("/finn_design.v"))).read_text()
nodes = sorted(set(re.findall(r"wire (\w+)_out0_V_TVALID;", design)))
probes = "".join(
    f"""
	int unsigned  P{i} = 0;
	always @(posedge clk)  if(!P{i} && dut.finn_design_i.{n}_out0_V_TVALID && dut.finn_design_i.{n}_out0_V_TREADY)  P{i} <= Cycle;"""
    for i, n in enumerate(nodes)
)
shows = "".join(f'\n\t\t$display("NODE {n} %0d", P{i} - InAt[0]);' for i, n in enumerate(nodes))

(work / "tb.sv").write_text(f"""`timescale 1ns/1ps
module tb;
	logic  clk = 0;
	always #2.5ns  clk = !clk;
	logic  rst_n = 0;
	uwire  s_rdy;
	logic  s_vld = 0;
	logic [{iw - 1}:0]  s_dat = '0;
	uwire  m_vld;
	uwire [{ow - 1}:0]  m_dat;
	finn_design_wrapper dut(
		.ap_clk(clk), .ap_rst_n(rst_n),
		.s_axis_0_tdata(s_dat), .s_axis_0_tvalid(s_vld), .s_axis_0_tready(s_rdy),
		.m_axis_0_tdata(m_dat), .m_axis_0_tvalid(m_vld), .m_axis_0_tready(1'b1){', .sim_finish(1\'b0)' if finish else ''}
	);
	int unsigned  Cycle = 0;
	int unsigned  InAt[$];
	int unsigned  OutAt[$];
	always @(posedge clk) begin
		Cycle <= Cycle + 1;
		if(s_vld && s_rdy)  InAt.push_back(Cycle);
		if(m_vld)  OutAt.push_back(Cycle);
	end
{probes}
	task automatic send(input int unsigned n);
		for(int unsigned i = 0; i < n; i++) begin
			s_vld <= 1;
			for(int unsigned b = 0; b < {iw}; b += 32)  s_dat[b +: 32] <= $urandom();
			@(posedge clk);
			while(!s_rdy)  @(posedge clk);
		end
		s_vld <= 0;
	endtask
	initial begin
		repeat(20) @(posedge clk);
		rst_n <= 1;
		repeat(20) @(posedge clk);
		send({FIN});
		repeat(600) @(posedge clk);
		$display("LATENCY %0d", OutAt[{FOUT} - 1] - InAt[0]);{shows}
		send(64 * {FIN});
		repeat(3000) @(posedge clk);
		$display("WORDS in %0d out %0d", InAt.size(), OutAt.size());
		if(OutAt.size() == 65 * {FOUT}) begin
			$display("INTERVAL_x1000 %0d", (OutAt[65 * {FOUT} - 1] - OutAt[34 * {FOUT} - 1]) * 1000 / 31);
			$display("LATENCY_LOADED %0d", OutAt[65 * {FOUT} - 1] - InAt[64 * {FIN}]);
		end
		$finish;
	end
endmodule : tb
""")
prj = []
for s in srcs:
    if s.endswith(".vh") or s.endswith(".svh"):
        continue
    prj.append(("sv" if s.endswith(".sv") else "verilog") + f" work {s}")
prj.append(f"sv work {work / 'tb.sv'}")
(work / "sim.prj").write_text("\n".join(prj) + "\n")
incs = sorted({str(Path(s).parent) for s in srcs if s.endswith((".vh", ".svh"))})
cmd = f"cd {work} && xvlog --relax -prj sim.prj {' '.join('-i ' + i for i in incs)} > xvlog.log 2>&1 && " \
      f"xvlog $XILINX_VIVADO/data/verilog/src/glbl.v > xvlog_glbl.log 2>&1 && xelab tb glbl --relax -L floating_point_v7_1_15 -L xbip_utils_v3_0_10 -L axi_utils_v2_0_6 -L xbip_pipe_v3_0_6 -L xbip_dsp48_wrapper_v3_0_4 -L xbip_dsp48_addsub_v3_0_6 -L xbip_dsp48_multadd_v3_0_6 -L xbip_bram18k_v3_0_6 -L mult_gen_v12_0_18 -L unisims_ver -L unimacro_ver -L secureip -L xpm -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 && xsim tbsim -R > xsim.log 2>&1"
r = subprocess.run(["bash", "-c", cmd])
log = (work / "xsim.log").read_text() if (work / "xsim.log").exists() else ""
res = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(LATENCY|INTERVAL_x1000|LATENCY_LOADED) (\d+)", log, re.M)}
print(build.name, "in", iw, "out", ow, res if res else f"FAILED (exit {r.returncode}), see {work}")
at = sorted((int(m.group(2)), m.group(1)) for m in re.finditer(r"^NODE (\w+) (\d+)", log, re.M))
prev = 0
for t, n in at:
    print(f"   {n:26s} output at {t:3d}   +{t - prev}")
    prev = t
