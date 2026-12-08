"""Drop the scalar Mul behind the last MatMul of a streamlined model, so that the network
ends in the integer accumulator of its last layer. usage: strip_mul.py IN.onnx OUT.onnx"""
import sys
from onnx import helper as oh, TensorProto
from qonnx.core.modelwrapper import ModelWrapper

m = ModelWrapper(sys.argv[1])
mul = m.graph.node[-1]
assert mul.op_type == "Mul" and m.get_initializer(mul.input[1]).ndim == 0
src = mul.input[0]
shape = m.get_tensor_shape(mul.output[0])
print("dropping scale", float(m.get_initializer(mul.input[1])), "output shape", shape)
m.graph.node.remove(mul)
for vi in [v for v in m.graph.value_info if v.name == src]:
    m.graph.value_info.remove(vi)
del m.graph.output[:]
m.graph.output.append(oh.make_tensor_value_info(src, TensorProto.FLOAT, shape))
m.save(sys.argv[2])
