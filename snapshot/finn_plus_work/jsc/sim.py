"""RTL simulation of a generated core (gen.py) on real test vectors: one input per cycle,
every output compared with the integer network. Prints the latency in cycles.
usage: sim.py NET.npz HWDIR [VECTORS]"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

net, hw = np.load(sys.argv[1]), Path(sys.argv[2]).resolve()
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
info = json.load(open(hw / "info.json"))
ib, fi, ab, L = int(net["ib"]), int(net["fi"]), int(net["ab"]), int(net["n"])
if "unsw" in net and int(net["unsw"]):
    u = np.load("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")["test"]
    d = dict(yte=u[:, -1].astype(np.int64))
    x = u[:n, :-1].astype(np.int64)
else:
    d = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
    x = np.clip(np.round(d["xte"][:n].astype(np.float64) * 2**fi), -(2 ** (ib - 1)), 2 ** (ib - 1) - 1).astype(np.int64)
it = net["in_trim"].astype(np.int64) if "in_trim" in net else 0
v = (x >> it) << it
for i in range(L):
    v = v @ net[f"w{i}"].astype(np.int64).T + net[f"b{i}"].astype(np.int64)
    if i < L - 1:
        t = net[f"trim{i}"].astype(np.int64) if f"trim{i}" in net else 0
        s = int(net["shifts"][i]) + t
        v = np.clip((v + (1 << (s - 1))) >> s, 0, (2**ab - 1) >> t) << t
isl, osl, iw, ow = info["in_slot"], info["out_slot"], info["in_bits"], info["out_bits"]
assert iw == isl * x.shape[1] and ow == osl * v.shape[1], (iw, isl, ow, osl)
ins = [sum((int(e) & (2**isl - 1)) << (k * isl) for k, e in enumerate(row)) for row in x]
outs = [sum((int(e) & (2**osl - 1)) << (k * osl) for k, e in enumerate(row)) for row in v]
sim = hw / "sim"
sim.mkdir(exist_ok=True)
(sim / "in.dat").write_text("\n".join(f"{e:x}" for e in ins) + "\n")
(sim / "out.dat").write_text("\n".join(f"{e:x}" for e in outs) + "\n")
(sim / "tb.sv").write_text(f"""`timescale 1ns/1ps
module tb;
	logic  clk = 0;
	always #2.5ns  clk = !clk;
	logic [{iw - 1}:0]  In[{n}];
	logic [{ow - 1}:0]  Exp[{n}];
	initial begin $readmemh("{sim / 'in.dat'}", In); $readmemh("{sim / 'out.dat'}", Exp); end
	logic [{iw - 1}:0]  din = '0;
	uwire [{ow - 1}:0]  dout;
	top dut(.clk, .din, .dout);
	int  latency = -1, errors = 0, checked = 0;
	initial begin
		repeat(4) @(posedge clk);
		for(int t = 0; t < {n} + 64; t++) begin
			// input t is sampled by edge t; the output of input k is visible after edge k + latency - 1
			din <= t < {n}? In[t] : '0;
			@(posedge clk);
			#1;
			if(latency < 0) begin
				if(dout === Exp[0])  latency = t + 1;
			end
			if(latency >= 0 && t + 1 - latency < {n}) begin
				if(dout !== Exp[t + 1 - latency])  errors++;
				checked++;
			end
		end
		$display("RESULT latency %0d checked %0d errors %0d", latency, checked, errors);
		$finish;
	end
endmodule : tb
""")
srcs = (hw / "files.txt").read_text().split()
prj = [("sv" if s.endswith(".sv") else "verilog") + f" work {s}" for s in srcs] + [f"sv work {sim / 'tb.sv'}"]
(sim / "sim.prj").write_text("\n".join(prj) + "\n")
subprocess.run(["bash", "-c", f"cd {sim} && xvlog --relax -prj sim.prj > xvlog.log 2>&1 && xelab tb --relax -timescale 1ns/1ps -s tbsim > xelab.log 2>&1 && xsim tbsim -R > xsim.log 2>&1"])
log = (sim / "xsim.log").read_text() if (sim / "xsim.log").exists() else "no xsim log: " + (sim / "xvlog.log").read_text()[-300:]
import re
res = re.findall(r"RESULT latency (-?\d+) checked (\d+) errors (\d+)", log)
acc = float(((v[:, 0] > 0) == d["yte"][:n]).mean()) if v.shape[1] == 1 else float((v.argmax(1) == d["yte"][:n]).mean())
print(hw.name, res[0] if res else log[-300:], f"accuracy on these {n} vectors {acc:.4f}")
if res:
    info.update(sim_latency=int(res[0][0]), sim_checked=int(res[0][1]), sim_errors=int(res[0][2]))
    json.dump(info, open(hw / "info.json", "w"), indent=1)
