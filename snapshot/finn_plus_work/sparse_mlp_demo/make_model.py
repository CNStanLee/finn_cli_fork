"""Export a small 4-bit MLP with pruned weights as QONNX (test vehicle for the sparsity work).

The network takes UINT4 inputs and ends in a TopK, so that it runs on integers end to end.
Writes sparse_mlp.onnx, input.npy and expected_output.npy.
"""
import numpy as np
import torch
from torch import nn

from brevitas.export import export_qonnx
from brevitas.nn import QuantLinear, QuantReLU
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.insert_topk import InsertTopK
from qonnx.util.cleanup import cleanup_model

torch.manual_seed(0)
SPARSITY = {"fc1": 0.9, "fc2": 0.5, "fc3": 0.0}


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = QuantLinear(64, 32, bias=False, weight_bit_width=4)
        self.act1 = QuantReLU(bit_width=4, return_quant_tensor=True)
        self.fc2 = QuantLinear(32, 16, bias=False, weight_bit_width=4)
        self.act2 = QuantReLU(bit_width=4, return_quant_tensor=True)
        self.fc3 = QuantLinear(16, 10, bias=False, weight_bit_width=4)

    def forward(self, x):
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc3(x)


model = MLP().eval()
for name, amount in SPARSITY.items():
    weight = getattr(model, name).weight
    weight.data *= torch.rand_like(weight) >= amount
    int_w = getattr(model, name).quant_weight().int()
    print(name, tuple(weight.shape), "zero fraction:", round(float((int_w == 0).float().mean()), 4))

x = torch.randint(0, 16, (1, 64)).float()
export_qonnx(model, x, "sparse_mlp_raw.onnx")
qonnx_model = cleanup_model(ModelWrapper("sparse_mlp_raw.onnx"))
qonnx_model.set_tensor_datatype(qonnx_model.graph.input[0].name, DataType["UINT4"])
qonnx_model = qonnx_model.transform(InsertTopK(k=1))
qonnx_model.save("sparse_mlp.onnx")
np.save("input.npy", x.numpy())
with torch.no_grad():
    logits = model(x)
np.save("expected_output.npy", logits.argmax(dim=1, keepdim=True).numpy().astype(np.float32))
print("exported sparse_mlp.onnx, expected class:", int(logits.argmax()))
