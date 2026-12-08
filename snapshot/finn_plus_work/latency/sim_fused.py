"""RTL simulation of a fused network (fused.py output + top.sv) against numpy.
usage: sim_fused.py MODEL_int.onnx FUSED_DIR"""
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper

model = ModelWrapper(sys.argv[1])
d = Path(sys.argv[2]).resolve()
top = (d / "top.sv").read_text()
iw = int(re.search(r"INPUT_STREAM_WIDTH\((\d+)\)", top).group(1))
ow = int(re.search(r"OUTPUT_STREAM_WIDTH\((\d+)\)", top).group(1))
idt = model.get_tensor_datatype(model.graph.input[0].name)
abits = idt.bitwidth()
mw = iw // abits
bipolar = idt.get_canonical_name() == "BIPOLAR"  # one bit per element, 1 for +1
lo, hi = (0, 1) if bipolar else (idt.min(), idt.max())
x = np.random.default_rng(7).integers(lo, hi + 1, size=(200, mw))
y = (2 * x - 1 if bipolar else x).astype(np.float64)
for node in model.graph.node:
    p = model.get_initializer(node.input[1]).astype(np.float64)
    if node.op_type == "MatMul":
        y = y @ p
    else:
        t = np.broadcast_to(np.ceil(p), (y.shape[1], p.shape[1]))
        y = (y[:, :, None] >= t[None]).sum(axis=2).astype(np.float64)
mh = y.shape[1]
slot = ow // mh
y = y.astype(np.int64)
assert (y.min() >= 0 and y.max() < 2**slot) or (y.min() >= -(2 ** (slot - 1)) and y.max() < 2 ** (slot - 1))
ins = [sum((int(v) & (2**abits - 1)) << (i * abits) for i, v in enumerate(row)) for row in x]
outs = [sum((int(v) & (2**slot - 1)) << (i * slot) for i, v in enumerate(row)) for row in y]
sim = d / "sim"
sim.mkdir(exist_ok=True)
(sim / "in.dat").write_text("\n".join(f"{v:x}" for v in ins) + "\n")
(sim / "out.dat").write_text("\n".join(f"{v:x}" for v in outs) + "\n")
iwb, owb = (iw + 7) // 8 * 8, (ow + 7) // 8 * 8
(sim / "tb.sv").write_text(f"""`timescale 1ns/1ps
module tb;
	logic  clk = 0;
	always #2.5ns  clk = !clk;
	logic  rst_n = 0;
	logic [{iw - 1}:0]  In[200];
	logic [{ow - 1}:0]  Exp[200];
	initial begin $readmemh("{sim / 'in.dat'}", In); $readmemh("{sim / 'out.dat'}", Exp); end
	uwire  s_rdy;
	logic  s_vld = 0;
	logic [{iwb - 1}:0]  s_dat = '0;
	uwire  m_vld;
	logic  m_rdy = 1;
	uwire [{owb - 1}:0]  m_dat;
	top dut(.ap_clk(clk), .ap_rst_n(rst_n), .in0_V_TDATA(s_dat), .in0_V_TVALID(s_vld), .in0_V_TREADY(s_rdy),
		.out0_V_TDATA(m_dat), .out0_V_TVALID(m_vld), .out0_V_TREADY(m_rdy));
	int unsigned  Cycle = 0, Fed = 0, Got = 0, Errors = 0, FirstIn = 0, FirstOut = 0;
	always @(posedge clk) begin
		Cycle <= Cycle + 1;
		if(rst_n) begin
			automatic int unsigned  nxt = Fed + (s_vld && s_rdy);
			if(s_vld && s_rdy) begin
				if(Fed == 0)  FirstIn <= Cycle;
				Fed <= nxt;
			end
			// first word alone, then back to back with random gaps and backpressure
			if(nxt < 200 && (nxt == 0 || Cycle > 200) && (nxt < 100 || $urandom()%4 != 0)) begin
				s_vld <= 1; s_dat <= In[nxt];
			end
			else  s_vld <= 0;
			m_rdy <= Got < 100 || ($urandom()%3 != 0);
			if(m_vld && m_rdy) begin
				if(Got == 0)  FirstOut <= Cycle;
				if(m_dat[{ow - 1}:0] !== Exp[Got])  Errors <= Errors + 1;
				Got <= Got + 1;
			end
		end
	end
	initial begin
		repeat(10) @(posedge clk);
		rst_n <= 1;
		repeat(3000) @(posedge clk);
		$display("RESULT got %0d errors %0d latency %0d", Got, Errors, FirstOut - FirstIn);
		$finish;
	end
endmodule : tb
""")
srcs = (d / "files.txt").read_text().split()
prj = [("sv" if s.endswith(".sv") else "verilog") + f" work {s}" for s in srcs] + [f"sv work {sim / 'tb.sv'}"]
(sim / "sim.prj").write_text("\n".join(prj) + "\n")
subprocess.run(["bash", "-c", f"cd {sim} && xvlog --relax -prj sim.prj > xvlog.log 2>&1 && xelab tb --relax -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 && xsim tbsim -R > xsim.log 2>&1"])
log = (sim / "xsim.log").read_text() if (sim / "xsim.log").exists() else "no xsim log"
print(d.name, re.findall(r"RESULT.*", log) or log[-400:])
