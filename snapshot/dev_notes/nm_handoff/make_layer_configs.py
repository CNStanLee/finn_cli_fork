"""Cross-check lane_nm.py against FINN+ and write the per-layer configuration of the models
that are to be trained. Needs the FINN+ environment (qonnx, finn).

usage: make_layer_configs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx.helper as oh
from onnx import TensorProto
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.lower_convs_to_matmul import LowerConvsToMatMul

from finn.util.sfcsr import sfcsr_group_beats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lane_nm import check_lane_nm, default_stride, finn_matrix, lane_nm_mask  # noqa: E402

REPO = Path("/mnt/data6/prj/finn_cli_fork")
rng = np.random.default_rng(1)

# 1. the input order of a lowered convolution is the one lane_nm.finn_matrix assumes
w = rng.standard_normal((8, 6, 3, 3)).astype(np.float32)
node = oh.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], group=1)
graph = oh.make_graph([node], "g", [oh.make_tensor_value_info("x", TensorProto.FLOAT, [1, 6, 8, 8])],
                      [oh.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 8, 8])])
m = ModelWrapper(oh.make_model(graph, opset_imports=[oh.make_opsetid("", 11)]))
m.set_initializer("w", w)
m = m.transform(InferShapes()).transform(LowerConvsToMatMul())
lowered = next(m.get_initializer(n.input[1]) for n in m.graph.node if n.op_type == "MatMul")
assert np.array_equal(lowered.T, finn_matrix(w)), "FINN lowers convolutions with another input order"
print("input order of a lowered convolution: matches")

# 2. FINN's own count of the beats of the sparse core: every multiplier cycle does work
for shape, n, mm, s in (((64, 64, 3, 3), 1, 4, 12), ((128, 64, 1, 1), 1, 4, 8), ((192, 768), 2, 8, 8), ((512, 512, 3, 3), 1, 8, 12)):
    w = rng.standard_normal(shape)
    mat = finn_matrix(w * lane_nm_mask(w, n, mm, s))
    for simd in (d for d in range(1, s + 1) if s % d == 0):
        for pe in (1, 4, mat.shape[0]):
            beats = int(sfcsr_group_beats(mat, pe, simd).sum())
            assert beats * pe * simd == np.count_nonzero(mat), (shape, simd, pe)
print("beats of the sparse core (finn.util.sfcsr): no idle multiplier cycle for any SIMD that divides the stride")


# RadioML runs at 16 to 64 cycles per input vector, where the layers are folded with a far larger SIMD than FINN's
# default limit allows (the transformer flow raises mvau_wwidth_max to 2048): 8 input words per lane
WIDE = {96: 12, 384: 48}


def entry(name, shape, bits, note="", wide=False):
    cols = int(np.prod(shape[1:]))
    e = dict(layer=name, weight_shape=list(shape), weight_bits=bits, inputs=cols)
    if bits > 4 or cols < 64:
        e.update(sparse=False, note=note or ("stays dense: first or last layer with 8 bit weights" if bits > 4
                                             else "stays dense: fewer than 64 inputs"))
        return e
    e.update(sparse=True, stride={f"M={mm}": WIDE[cols] if wide else default_stride(cols, mm, bits) for mm in (4, 8)})
    if wide:
        e["note"] = "stride above FINN's default limit, for 16 to 64 cycles per input vector"
    if note:
        e["note"] = note
    return e


# 3. ResNet-18: the convolutions of the FINN+ model in graph order (the ImageNet version shares all but the stem and the classifier)
m = ModelWrapper(str(REPO / "models/resnet18/resnet18_w3a3_cifar100.onnx"))
layers = []
for node in m.graph.node:
    if node.op_type not in ("Conv", "Gemm", "MatMul"):
        continue
    q = m.find_producer(node.input[1])
    wt = m.get_initializer(q.input[0]) if q is not None and q.op_type == "Quant" else m.get_initializer(node.input[1])
    bits = int(m.get_initializer(q.input[3])) if q is not None and q.op_type == "Quant" else 8
    kind = "fc" if wt.ndim == 2 else f"conv{wt.shape[2]}x{wt.shape[3]}"
    layers.append(entry(f"{len(layers):02d}_{kind}_{wt.shape[1]}to{wt.shape[0]}", wt.shape, bits))
json.dump(dict(model="ResNet-18 W3A3, CIFAR-100 (FINN+ models/resnet18)", layers=layers), open(HERE / "layers_resnet18_cifar100.json", "w"), indent=1)
imnet = [entry("00_conv7x7_3to64", (64, 3, 7, 7), 8)] + layers[1:-1] + [entry(f"{len(layers) - 1:02d}_fc_512to1000", (1000, 512), 8)]
json.dump(dict(model="ResNet-18 W3A3, ImageNet (standard topology; residual stages as in the CIFAR-100 model)", layers=imnet),
          open(HERE / "layers_resnet18_imagenet.json", "w"), indent=1)

# 3b. MobileNet-V1 (finn-examples, W4A4): weights are integers already; the depthwise convolutions
# (9 inputs per channel) and the first pointwise one (32 inputs) stay dense
m = ModelWrapper(str(REPO / "models/mobilenetv1/mobilenetv1-w4a4_pre_post_tidy_opset-11.onnx"))
layers = []
for node in m.graph.node:
    wt = m.get_initializer(node.input[1]) if node.op_type in ("Conv", "MatMul") else None
    if wt is None:
        continue
    wt = wt.T if node.op_type == "MatMul" else wt  # (out, in)
    bits = int(np.abs(wt).max()).bit_length() + 1
    group = next((a.i for a in node.attribute if a.name == "group"), 1)
    kind = "fc" if wt.ndim == 2 else ("dw" if group > 1 else "conv") + f"{wt.shape[2]}x{wt.shape[3]}"
    note = "depthwise: 9 weights per channel" if group > 1 else ""
    layers.append(entry(f"{len(layers):02d}_{kind}_{wt.shape[1] * group}to{wt.shape[0]}", wt.shape, bits, note))
json.dump(dict(model="MobileNet-V1 W4A4, ImageNet (FINN+ models/mobilenetv1)", layers=layers),
          open(HERE / "layers_mobilenetv1_imagenet.json", "w"), indent=1)

# 4. transformers: the constant matrices of the streamlined FINN+ models in graph order, as torch.nn.Linear weights (out, in)
for name in ("vision", "radioml"):
    m = ModelWrapper(str(REPO / f"models/transformer/finn-transformers/{name}/streamlined.onnx"))
    layers = []
    for node in m.graph.node:
        if node.op_type != "MatMul" or m.get_initializer(node.input[1]) is None:
            continue
        wt = m.get_initializer(node.input[1]).T  # (out, in)
        bits = int(np.abs(wt).max()).bit_length() + 1
        layers.append(entry(f"{len(layers):02d}_linear_{wt.shape[1]}to{wt.shape[0]}", wt.shape, bits, wide=name == "radioml"))
    json.dump(dict(model=f"transformer {name} (FINN+ models/transformer/finn-transformers/{name})", layers=layers),
              open(HERE / f"layers_transformer_{name}.json", "w"), indent=1)

for f in sorted(HERE.glob("layers_*.json")):
    d = json.load(open(f))
    sp = [x for x in d["layers"] if x["sparse"]]
    tot = sum(int(np.prod(x["weight_shape"])) for x in d["layers"])
    cov = sum(int(np.prod(x["weight_shape"])) for x in sp)
    print(f"{f.name}: {len(sp)} of {len(d['layers'])} layers get a mask, {cov / tot:.1%} of the weights; strides "
          + ", ".join(sorted({f"{x['inputs']}->{x['stride']['M=4']}/{x['stride']['M=8']}" for x in sp}, key=lambda t: int(t.split('-')[0]))))

# 5. the pattern on the published weights (no retraining): how far are they from 1:4?
m = ModelWrapper(str(REPO / "models/transformer/finn-transformers/vision/streamlined.onnx"))
wt = next(m.get_initializer(n.input[1]).T for n in m.graph.node if n.op_type == "MatMul" and m.get_initializer(n.input[1]) is not None and m.get_initializer(n.input[1]).shape == (192, 768))
r = check_lane_nm(wt, 1, 4, 8)
print(f"published vision transformer, a 192->768 layer as it is: density {r['density']:.2f}, most nonzeros in a group of 4: {r['max_per_group']}, fill {min(r['fill'].values()):.2f}")
