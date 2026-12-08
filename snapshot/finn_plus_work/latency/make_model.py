"""Export a JSC-size MLP (16-64-32-32-5) with random pruned weights as QONNX.

Latency test vehicle: the cycle counts of the generated hardware do not depend on training.
usage: make_model.py NAME W_FIRST A_IN W_REST A_HIDDEN [SPARSITY]
Writes NAME.onnx (INT<A_IN> inputs, no TopK: the output is the last layer's accumulator).
"""
import sys
import numpy as np
import torch
from torch import nn

from brevitas.export import export_qonnx
from brevitas.nn import QuantLinear, QuantReLU
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.cleanup import cleanup_model

name = sys.argv[1]
w_first, a_in, w_rest, a_hid = (int(a) for a in sys.argv[2:6])
sparsity = float(sys.argv[6]) if len(sys.argv) > 6 else 0.75
torch.manual_seed(0)
SIZES = (16, 64, 32, 32, 5)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i in range(4):
            layers.append(QuantLinear(SIZES[i], SIZES[i + 1], bias=False,
                                      weight_bit_width=w_first if i == 0 else w_rest))
            if i < 3:
                layers.append(QuantReLU(bit_width=a_hid, return_quant_tensor=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


model = MLP().eval()
for layer in model.layers:
    if isinstance(layer, QuantLinear):
        layer.weight.data *= torch.rand_like(layer.weight) >= sparsity
        q = layer.quant_weight().int()
        print(tuple(q.shape), "zero fraction:", round(float((q == 0).float().mean()), 3))

lo, hi = -(2 ** (a_in - 1)), 2 ** (a_in - 1) - 1
x = torch.randint(lo, hi + 1, (1, 16)).float()
export_qonnx(model, x, f"{name}_raw.onnx")
m = cleanup_model(ModelWrapper(f"{name}_raw.onnx"))
m.set_tensor_datatype(m.graph.input[0].name, DataType[f"INT{a_in}"])
m.save(f"{name}.onnx")
print("exported", name)
