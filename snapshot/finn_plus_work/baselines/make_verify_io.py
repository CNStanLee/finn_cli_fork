"""Write verification inputs and expected outputs for a network of make_configs.py.

The reference is the Python execution of the model as it enters step_qonnx_to_finn (the raw
QONNX model, with the pre- and post-processing of the custom steps where the flow adds them),
so that neither the FINN conversion nor the hardware is part of the expected outputs.

usage: make_verify_io.py <reference model> <model with the input datatype> <out dir>... [n]
"""
import sys
from pathlib import Path

import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.util.basic import gen_finn_dt_tensor

args = sys.argv[1:]
n = int(args.pop()) if args[-1].isdigit() else 8
ref_path, dt_path, outs = args[0], args[1], args[2:]
ref = ModelWrapper(ref_path).transform(InferShapes())
typed = ModelWrapper(dt_path)
idt = typed.get_tensor_datatype(typed.get_first_global_in())
ishape = ref.get_tensor_shape(ref.get_first_global_in())
np.random.seed(2026)
inputs, outputs = [], []
for _ in range(n):
    x = gen_finn_dt_tensor(idt, ishape).astype(np.float32)
    y = execute_onnx(ref, {ref.get_first_global_in(): x})[ref.get_first_global_out()]
    inputs.append(x[0])
    outputs.append(y[0])
inputs, outputs = np.stack(inputs), np.stack(outputs)
for out in outs:
    np.save(Path(out) / "input.npy", inputs)
    np.save(Path(out) / "expected_output.npy", outputs)
print(f"{Path(ref_path).name}: input {idt.name} {inputs.shape}, output {outputs.shape}, "
      f"distinct outputs {len(np.unique(outputs.reshape(n, -1), axis=0))}: {outputs.reshape(n, -1)[:, :4].tolist()}")
