# Custom ResNet-18 (CIFAR-100, W3A3) steps for the ORIGINAL (upstream Xilinx/finn 5c6d9b50) compiler.
# Adapted from the finn-examples / DAC2026 ResNet-50 custom steps; only transformations that ship
# with upstream FINN 5c6d9b50 and its pinned qonnx are used.
# The residual Add is converted with upstream's InferElementwiseBinaryOperation (ElementwiseAdd),
# the same operator the FINN+ reference build uses; thresholds are standalone (as in the FINN+ build).

import math

import numpy as np
from onnx import helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.base import Transformation
from qonnx.util.basic import get_by_name

from finn.transformation.qonnx.infer_quant_avg_pool_2d import _get_signed_from_upstream
from qonnx.transformation.batchnorm_to_affine import BatchNormToAffine
from qonnx.transformation.double_to_single_float import DoubleToSingleFloat
from qonnx.transformation.fold_constants import FoldConstants
from qonnx.transformation.general import (
    ConvertDivToMul,
    ConvertSubToAdd,
    GiveReadableTensorNames,
    GiveUniqueNodeNames,
    GiveUniqueParameterTensors,
    RemoveStaticGraphInputs,
    RemoveUnusedTensors,
    SortGraph,
)
from qonnx.transformation.infer_data_layouts import InferDataLayouts
from qonnx.transformation.infer_datatypes import InferDataTypes
from qonnx.transformation.infer_shapes import InferShapes
from qonnx.transformation.lower_convs_to_matmul import LowerConvsToMatMul
from qonnx.transformation.remove import RemoveIdentityOps

import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw
from finn.builder.build_dataflow_config import DataflowBuildConfig
from finn.transformation.move_reshape import RemoveCNVtoFCFlatten
from finn.transformation.streamline import Streamline
from finn.transformation.streamline.absorb import (
    Absorb1BitMulIntoConv,
    Absorb1BitMulIntoMatMul,
    AbsorbAddIntoMultiThreshold,
    AbsorbConsecutiveTransposes,
    AbsorbMulIntoMultiThreshold,
    AbsorbSignBiasIntoMultiThreshold,
    AbsorbTransposeIntoFlatten,
    AbsorbTransposeIntoMultiThreshold,
    FactorOutMulSignMagnitude,
)
from finn.transformation.streamline.collapse_repeated import (
    CollapseRepeatedAdd,
    CollapseRepeatedMul,
)
from finn.transformation.streamline.reorder import (
    MoveAddPastConv,
    MoveAddPastJoinAdd,
    MoveAddPastMul,
    MoveLinearPastFork,
    MoveMaxPoolPastMultiThreshold,
    MoveMulPastJoinAdd,
    MoveScalarAddPastMatMul,
    MoveScalarLinearPastInvariants,
    MoveScalarMulPastConv,
    MoveScalarMulPastMatMul,
    MoveTransposePastFork,
    MoveTransposePastJoinAdd,
)
from finn.transformation.streamline.round_thresholds import RoundAndClipThresholds
from finn.transformation.streamline.sign_to_thres import ConvertSignToThres


def _tidy(model):
    model = model.transform(RemoveUnusedTensors())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(SortGraph())
    return model


def _summary(model, tag):
    from collections import Counter

    c = Counter(n.op_type for n in model.graph.node)
    print(f"[{tag}] {len(model.graph.node)} nodes: {dict(c)}", flush=True)


class AvgPoolAndTruncV2ToQuantAvgPool(Transformation):
    """The model was exported by a newer Brevitas: its final TruncAvgPool is AveragePool -> Trunc
    with the 6-input Trunc of qonnx opset 2 (x, scale, zeropt, in_bits, out_scale, out_bits) and
    no Mul(k*k) in between. Upstream FINN 5c6d9b50 (qonnx 0630cea) only knows the 5-input Trunc
    and the AveragePool -> Mul -> Trunc pattern (AvgPoolAndTruncToQuantAvgPool), so it leaves this
    pair unconverted. This rewrites it into the same Div -> QuantAvgPool2d -> Mul form that
    upstream's AvgPoolAndTruncToQuantAvgPool produces, with the Trunc v2 semantics:
      y = clamp(floor(round(avg / scale) / 2^t)) * out_scale,  t = round(log2(out_scale / scale)).
    avg / scale is the integer sum over the k*k window; QuantAvgPool2d returns floor(sum / 2^shift)
    with shift = max(0, bitlen((2^ibits - 1) k^2) - obits)."""

    def apply(self, model):
        graph = model.graph
        for idx, n in enumerate(graph.node):
            if n.op_type != "AveragePool":
                continue
            succ = model.find_direct_successors(n)
            if succ is None or len(succ) != 1 or succ[0].op_type != "Trunc":
                continue
            t_node = succ[0]
            if len(t_node.input) != 6:
                continue
            k = get_by_name(n.attribute, "kernel_shape").ints
            s = get_by_name(n.attribute, "strides").ints
            pads = get_by_name(n.attribute, "pads")
            assert len(set(k)) == 1 and len(set(s)) == 1
            assert pads is None or set(pads.ints) == {0}
            k, s = int(k[0]), int(s[0])
            rm = get_by_name(t_node.attribute, "rounding_mode").s.upper()
            assert rm == b"FLOOR", rm
            vals = [model.get_initializer(x) for x in t_node.input[1:]]
            assert all(v is not None for v in vals), "Trunc parameters must be static"
            scale, zeropt, in_bits, out_scale, out_bits = [float(np.asarray(v).flatten()[0]) for v in vals]
            assert zeropt == 0.0
            signed = _get_signed_from_upstream(model, t_node)
            in_bits, out_bits = int(in_bits), int(out_bits)
            ibits = math.floor(math.log(2**in_bits / (k * k), 2))
            max_sum = (2 ** (ibits - 1) if signed else 2**ibits - 1) * k * k
            sum_bits = int(max_sum).bit_length()
            t = int(np.round(np.log2(out_scale / scale)))
            if t <= 0:
                # no bits dropped: QuantAvgPool2d must not shift, output = sum * scale
                obits = out_bits
                assert sum_bits - obits <= 0
                assert max_sum * 2 ** (-t) <= 2**out_bits - 1, "Trunc v2 would clamp"
                mul_val = scale
            else:
                obits = sum_bits - t
                assert obits <= out_bits, "Trunc v2 would clamp"
                mul_val = out_scale
            # scale of the integer input: reuse the producer's scalar Mul value when it matches,
            # so that streamlining can cancel Mul/Div exactly
            div_val = scale * k * k
            prod = model.find_producer(n.input[0])
            if prod is not None and prod.op_type == "Mul":
                pv = model.get_initializer(prod.input[1])
                if pv is not None and pv.size == 1 and abs(float(pv.flatten()[0]) / div_val - 1) < 1e-5:
                    div_val = float(pv.flatten()[0])
            div_t = model.make_new_valueinfo_name()
            model.set_initializer(div_t, np.asarray(div_val, dtype=np.float32))
            div_out = model.make_new_valueinfo_name()
            qap_out = model.make_new_valueinfo_name()
            mul_t = model.make_new_valueinfo_name()
            model.set_initializer(mul_t, np.asarray(mul_val, dtype=np.float32))
            new_nodes = [
                helper.make_node("Div", [n.input[0], div_t], [div_out]),
                helper.make_node(
                    "QuantAvgPool2d",
                    [div_out],
                    [qap_out],
                    domain="qonnx.custom_op.general",
                    stride=s,
                    kernel=k,
                    ibits=ibits,
                    obits=obits,
                    signed=int(signed),
                    data_layout="NCHW",
                ),
                helper.make_node("Mul", [qap_out, mul_t], [t_node.output[0]]),
            ]
            for i, nn in enumerate(new_nodes):
                graph.node.insert(idx + i, nn)
            graph.node.remove(n)
            graph.node.remove(t_node)
            print(
                f"[trunc_v2] AveragePool(k={k},s={s})+Trunc_v2(scale={scale}, in_bits={in_bits}, "
                f"out_scale={out_scale}, out_bits={out_bits}) -> Div({div_val}) -> "
                f"QuantAvgPool2d(ibits={ibits}, obits={obits}, signed={int(signed)}) -> Mul({mul_val})",
                flush=True,
            )
            model = model.transform(InferShapes())
            model = model.transform(InferDataTypes())
            return model, True
        return model, False


def step_r18_trunc_v2_to_quantavgpool(model: ModelWrapper, cfg: DataflowBuildConfig):
    model = model.transform(AvgPoolAndTruncV2ToQuantAvgPool())
    return model


def step_r18_tidy(model: ModelWrapper, cfg: DataflowBuildConfig):
    # as step_resnet50_tidy, without InsertTopK: the output stays the 100 logits,
    # like the FINN+ reference build
    model = model.transform(GiveUniqueParameterTensors())
    model = model.transform(InferShapes())
    model = model.transform(FoldConstants())
    model = model.transform(RemoveStaticGraphInputs())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(InferDataTypes())
    _summary(model, "tidy")
    return model


def _streamline_linear(model):
    for trn in [
        ConvertSubToAdd(),
        ConvertDivToMul(),
        RemoveIdentityOps(),
        CollapseRepeatedMul(),
        BatchNormToAffine(),
        ConvertSignToThres(),
        AbsorbSignBiasIntoMultiThreshold(),
        MoveAddPastMul(),
        MoveScalarAddPastMatMul(),
        MoveAddPastConv(),
        MoveScalarMulPastMatMul(),
        MoveScalarMulPastConv(),
        MoveScalarLinearPastInvariants(),
        MoveAddPastMul(),
        CollapseRepeatedAdd(),
        CollapseRepeatedMul(),
        AbsorbAddIntoMultiThreshold(),
        FactorOutMulSignMagnitude(),
        MoveMaxPoolPastMultiThreshold(),
        AbsorbMulIntoMultiThreshold(),
        Absorb1BitMulIntoMatMul(),
        Absorb1BitMulIntoConv(),
        RoundAndClipThresholds(),
    ]:
        model = model.transform(trn)
        model = model.transform(GiveUniqueNodeNames())
    return model


def _streamline_nonlinear(model):
    # upstream names of the ResNet-50 "MoveLinearPastEltwiseAdd": identical scalar Mul/Add on both
    # inputs of the residual Add are moved past it
    for trn in [MoveMulPastJoinAdd(), MoveAddPastJoinAdd(), MoveLinearPastFork()]:
        model = model.transform(trn)
        model = model.transform(GiveUniqueNodeNames())
    return model


def _transposes(model):
    for _ in range(8):
        n_before = len(model.graph.node)
        for trn in [
            MoveTransposePastJoinAdd(),
            MoveTransposePastFork(),
            AbsorbTransposeIntoMultiThreshold(),
            AbsorbConsecutiveTransposes(),
            AbsorbTransposeIntoFlatten(),
        ]:
            model = model.transform(trn)
            model = model.transform(InferDataLayouts())
        model = _tidy(model)
        if len(model.graph.node) == n_before:
            break
    return model


def _fix_stale_param_dtypes(model):
    """Upstream FoldQuantWeights annotates the folded final-layer bias as INT32; after streamlining
    moves the scale Mul ahead of the bias Add, the bias values are no longer integers but keep the
    INT32 annotation (HW would round the bias to 0, execution raises 'Rounding error is too high').
    Re-annotate such parameters as FLOAT32 (this is what the FINN+ reference build ends up with)."""
    for n in model.graph.node:
        for i in n.input[1:]:
            v = model.get_initializer(i)
            if v is None:
                continue
            dt = model.get_tensor_datatype(i)
            if dt.is_integer() and not np.all(np.round(v) == v):
                print(f"[dtype-fix] {n.op_type} {n.name} param {i}: {dt.name} -> FLOAT32", flush=True)
                model.set_tensor_datatype(i, DataType["FLOAT32"])
    return model


def step_r18_streamline(model: ModelWrapper, cfg: DataflowBuildConfig):
    for _ in range(4):
        model = _streamline_linear(model)
        model = _streamline_nonlinear(model)
        model = _tidy(model)
    model = model.transform(DoubleToSingleFloat())
    _summary(model, "streamline/linear+nonlinear")
    # lower convolutions and get rid of the layout transposes
    model = model.transform(LowerConvsToMatMul())
    model = _tidy(model)
    model = _transposes(model)
    model = model.transform(Streamline())
    model = _streamline_linear(model)
    model = _transposes(model)
    model = model.transform(InferDataLayouts())
    model = model.transform(RemoveUnusedTensors())
    model = _fix_stale_param_dtypes(model)
    model = model.transform(InferDataTypes())
    _summary(model, "streamline/lowered")
    return model


def step_r18_convert_to_hw(model: ModelWrapper, cfg: DataflowBuildConfig):
    model = model.transform(InferDataLayouts())
    model = model.transform(DoubleToSingleFloat())
    model = model.transform(InferDataTypes())
    model = model.transform(SortGraph())
    trns = []
    if cfg.standalone_thresholds:
        trns.append(to_hw.InferThresholdingLayer)
    trns += [
        to_hw.InferQuantizedMatrixVectorActivation,
        to_hw.InferThresholdingLayer,
        to_hw.InferPool,
        to_hw.InferConvInpGen,
        to_hw.InferDuplicateStreamsLayer,
        to_hw.InferElementwiseBinaryOperation,
        to_hw.InferLabelSelectLayer,
    ]
    for trn in trns:
        model = model.transform(trn())
        model = model.transform(InferDataLayouts())
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(InferDataTypes())
    model = model.transform(RemoveCNVtoFCFlatten())
    model = model.transform(AbsorbConsecutiveTransposes())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    model = model.transform(RemoveUnusedTensors())
    model = model.transform(SortGraph())
    model = model.transform(InferDataLayouts())
    _summary(model, "convert_to_hw")
    for n in model.graph.node:
        if not n.domain.startswith("finn.custom_op.fpgadataflow"):
            print("  non-HW node:", n.op_type, n.name, list(n.input)[:2], flush=True)
    return model
