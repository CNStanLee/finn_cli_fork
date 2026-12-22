import re, sys
import numpy as np
from qonnx.core.datatype import DataType
from finn.custom_op.fpgadataflow.rtl import da_codegen as g
bits, levels = 4, 15
rng = np.random.default_rng(bits)
W = rng.integers(-7, 8, size=(24, 12)) * (rng.random((24, 12)) < 0.4)
steps = np.arange(1, levels + 1) * 8 - 40
layers = [g.FusedLayer("matmul", W.astype(np.float32)), g.FusedLayer("threshold", np.tile(steps, (12, 1)), 0, DataType["UINT4"])]
core = g.build_fused_core(layers, DataType["UINT4"], DataType["UINT4"], 24, "fused", latency_cutoff=1000.0, act_mode="compare")
for module in "".join(core.files.values()).split("endmodule"):
    for kind, values, operands, name in re.findall(r"fused_(shift_adder|ternary_adder) #\(([-0-9,]+)\) op_\d+ \((.*),(v\d+)\[\d+:0\]\);", module):
        p = [int(v) for v in values.split(",")]
        if kind == "shift_adder" and "'b" in operands:
            uses = set(re.findall(rf"\b{name}(\[[\d:]+\])", module)) - {f"[{p[4]-1}:0]"}
            if uses != {f"[{p[4]-1}:{p[4]-1}]"}:
                print(name, p, operands, uses, [l.strip()[:150] for l in module.split("\n") if re.search(rf"\b{name}\b", l)])
