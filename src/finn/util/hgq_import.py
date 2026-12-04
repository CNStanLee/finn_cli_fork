# Copyright (C) 2026, Changhong Li
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Import a model quantized with HGQ (high-granularity quantization) into FINN+.

HGQ (``hgq2``, Keras 3) trains a bit width for every weight and every activation and
penalizes their estimated cost (EBOPs) during training, so that most weights end up with few
bits or none. Its activations are fixed-point numbers that wrap around, which no threshold
layer can express. Such a model is therefore not converted layer by layer: alkaid traces the
whole model into one combinational program (``alkaid.converter.trace_model``), bit-exact to
the Keras model, and FINN+ implements that program as one fully unrolled node
(``FusedLayers_rtl`` with a ``program``), pipelined to the clock target, in the stream wrapper
of the distributed-arithmetic MVU.

Usage::

    import keras
    from finn.util.hgq_import import import_hgq_model

    model = keras.models.load_model("model.keras", compile=False)
    finn_model = import_hgq_model(model)
    finn_model.save("model_finn.onnx")

The ONNX model takes the inputs as the first quantizer of the HGQ model leaves them (the
fixed-point values, not the raw features), scales them to integers, runs the node and scales
its integer outputs back, so that executing it gives the outputs of the Keras model. Build it
with the steps of :data:`HGQ_BUILD_STEPS`, which start at the dataflow partition; the scaling
stays outside the partition.

Training with HGQ is HGQ's business; two of its options matter for FINN+: the inputs need a
quantizer (``iq_conf`` of the first layer, or ``inputs_kif`` here for inputs that are
fixed-point already), and the EBOPs of a convolution, which FINN+ would fold rather than
unroll, can be weighted by its ``parallelization_factor`` so that the training does not
squeeze its bits as if every pixel had hardware of its own.
"""

from __future__ import annotations

import numpy as np
from onnx import TensorProto, helper
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import qonnx_make_model
from typing import Any

from finn.custom_op.fpgadataflow.rtl.da_codegen import program_formats, program_to_string

#: Build steps for a model from :func:`import_hgq_model` (or :func:`program_model`): it is a
#: hardware node already, between the scaling of its inputs and outputs.
HGQ_BUILD_STEPS = [
    "step_create_dataflow_partition",
    "step_apply_folding_config",
    "step_generate_estimate_reports",
    "step_generate_hardware",
    "step_create_stitched_ip",
    "step_measure_rtlsim_performance",
    "step_out_of_context_synthesis",
    "step_prepare_synthesis",
    "step_synthesize_bitfile",
    "step_make_driver",
    "step_deployment_package",
]


def _int_type(signed: bool, bits: int) -> DataType:
    """Return the FINN integer datatype of the given sign and width."""
    return DataType[f"{'INT' if signed else 'UINT'}{max(bits, 1)}"]


def program_model(comb: Any, name: str = "program", clk_ns: float = 5.0) -> ModelWrapper:
    """Return a FINN+ model that computes an alkaid program (``CombLogic``) in one node.

    The model scales its fixed-point inputs to integers (a ``Mul`` by ``2**in_frac``), runs
    a ``FusedLayers_rtl`` node with the program and scales its integer outputs back (a ``Mul``
    by ``2**-out_frac``). The node is solved for ``clk_ns``, so that its cost is known to the
    estimates; the build pipelines it again for its own clock target.
    """
    (ki, ii, fi), (ko, io, fo) = program_formats(comb)
    out_frac = max(fo, 0)
    idt, odt = _int_type(ki, int(ki) + ii + fi), _int_type(ko, int(ko) + io + out_frac)
    mw, mh = (int(v) for v in comb.shape)
    node = helper.make_node(
        "FusedLayers_rtl",
        ["x_int"],
        ["y_int"],
        name=f"FusedLayers_rtl_{name}",
        domain="finn.custom_op.fpgadataflow.rtl",
        backend="fpgadataflow",
        MW=mw,
        MH=mh,
        inputDataType=idt.name,
        outputDataType=odt.name,
        numInputVectors=[1],
        program=program_to_string(comb),
        in_frac=int(fi),
        out_frac=int(out_frac),
    )
    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["global_in", "in_scale"], ["x_int"], name="Mul_in"),
            node,
            helper.make_node("Mul", ["y_int", "out_scale"], ["global_out"], name="Mul_out"),
        ],
        name,
        [helper.make_tensor_value_info("global_in", TensorProto.FLOAT, [1, mw])],
        [helper.make_tensor_value_info("global_out", TensorProto.FLOAT, [1, mh])],
        value_info=[
            helper.make_tensor_value_info("x_int", TensorProto.FLOAT, [1, mw]),
            helper.make_tensor_value_info("y_int", TensorProto.FLOAT, [1, mh]),
        ],
    )
    model = ModelWrapper(qonnx_make_model(graph, producer_name="finn.util.hgq_import"))
    model.set_initializer("in_scale", np.asarray(2.0**fi, dtype=np.float32))
    model.set_initializer("out_scale", np.asarray(2.0**-out_frac, dtype=np.float32))
    model.set_tensor_datatype("x_int", idt)
    model.set_tensor_datatype("y_int", odt)
    getCustomOp(model.graph.node[1]).build_core(model, clk_ns, model.graph.node[1].name)
    return model


def import_hgq_model(
    model: Any,
    inputs_kif: tuple[int, int, int] | None = None,
    hard_dc: int = 2,
    search_all_decompose_dc: bool = True,
    clk_ns: float = 5.0,
) -> ModelWrapper:
    """Trace an HGQ (Keras 3) model with alkaid and return it as a FINN+ model.

    Args:
        model: the Keras model, with HGQ layers (``hgq.layers``).
        inputs_kif: (signed, integer bits, fractional bits) of the inputs, for a model whose
            first layer has no input quantizer; None takes the format of that quantizer.
        hard_dc: depth constraint of the adder trees, as ``da_hard_dc`` of the DA MVU.
        search_all_decompose_dc: search all decompositions, as the DA MVU does.
        clk_ns: clock target the node is solved for at import.

    Returns:
        The model of :func:`program_model`, bit-exact to ``model.predict`` on inputs as the
        first quantizer of the model leaves them.
    """
    from alkaid.converter import trace_model
    from alkaid.trace import HWConfig, trace

    options = {} if inputs_kif is None else {"inputs_kif": inputs_kif}
    inp, out = trace_model(
        model,
        hwconf=HWConfig(1, 1, -1),
        solver_options={"hard_dc": hard_dc, "search_all_decompose_dc": search_all_decompose_dc},
        **options,
    )
    return program_model(trace(inp, out), name=model.name or "hgq", clk_ns=clk_ns)
