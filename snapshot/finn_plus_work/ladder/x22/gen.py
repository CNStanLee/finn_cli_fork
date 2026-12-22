"""Verilog of a fused network: gen.py NET old|new CUTOFF OUTDIR (new: with the delay of the constant adders)."""
import sys
from pathlib import Path
import numpy as np
from qonnx.core.datatype import DataType
from finn.custom_op.fpgadataflow.rtl import da_codegen as dc
new = dc._with_constant_adder_delay
n = sys.argv[1]
z = np.load(f"/mnt/data6/finn_plus_work/jsc/nets/{n}.npz"); L, ib, ab = int(z["n"]), int(z["ib"]), int(z["ab"]); A = 2**ab - 1
uns = bool(int(z["unsw"])) if "unsw" in z.files else False
layers = []
for i in range(L):
    w, b = z[f"w{i}"].astype(np.int64), z[f"b{i}"].astype(np.int64)
    layers.append(dc.FusedLayer("matmul", w.T))
    if i < L - 1:
        s = int(z["shifts"][i]); k = np.arange(1, A + 1)
        layers.append(dc.FusedLayer("threshold", (k[None] << s) - (1 << (s - 1)) - b[:, None], 0, DataType[f"UINT{ab}"]))
    else:
        layers.append(dc.FusedLayer("add", b))
idt = DataType["BINARY" if ib == 1 else (f"UINT{ib}" if uns else f"INT{ib}")]

if sys.argv[2] == "old":
    dc._with_constant_adder_delay = lambda c: c
c = dc.build_fused_core(layers, idt, DataType["INT24"], layers[0].params.shape[0], "net_core", latency_cutoff=float(sys.argv[3]))
out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
for f, t in c.files.items():
    (out / f).write_text(t)
(out / "files.txt").write_text("\n".join(str((out / f).resolve()) for f in c.files if f.endswith(".v")) + "\n")
print(c.top_name, c.latency_cycles, sorted(c.files))
