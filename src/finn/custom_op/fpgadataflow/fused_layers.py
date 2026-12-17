# Copyright (C) 2026, Changhong Li
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A chain of fully unrolled matrix and threshold layers, or a whole program traced by alkaid
(e.g. from an HGQ model), as one hardware node."""

import hashlib
import numpy as np
from onnx import NodeProto
from qonnx.core.datatype import BaseDataType, DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.general.multithreshold import multithreshold
from typing import TYPE_CHECKING, Any, cast

from finn.custom_op.fpgadataflow import register_custom_op
from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp, NodeAttrTypes
from finn.util.logging import log

if TYPE_CHECKING:
    from onnx import GraphProto

    from finn.custom_op.fpgadataflow.rtl.da_codegen import FusedLayer


_PROGRAMS: dict[str, object] = {}


def _program(text: str) -> Any:
    """Return the decoded program of a node attribute, decoded once per process."""
    from finn.custom_op.fpgadataflow.rtl.da_codegen import program_from_string

    key = hashlib.sha256(text.encode()).hexdigest()
    if key not in _PROGRAMS:
        if len(_PROGRAMS) >= 8:
            _PROGRAMS.pop(next(iter(_PROGRAMS)))
        _PROGRAMS[key] = program_from_string(text)
    return _PROGRAMS[key]


@register_custom_op
class FusedLayers(HWCustomOp):
    """Consecutive fully unrolled layers with constant parameters, fused into one node by
    :class:`finn.transformation.fpgadataflow.fuse_unrolled_layers.FuseUnrolledLayers`.

    The node takes one input vector of ``MW`` elements per cycle and returns one output
    vector of ``MH`` elements per cycle, as the fully unrolled layers did, but computes the
    whole chain in one pipelined adder graph, without streams, FIFOs or flow control in
    between (``FusedLayers_rtl``).

    Inputs: ``input[0]`` is the data, of shape ``numInputVectors + [MW]``; then one
    initializer per layer, in the order of ``layer_kinds``: the weights ``(rows, cols)`` of a
    ``matmul`` layer (``y = x @ W``, as an MVAU) and the thresholds ``(channels or 1, steps)``
    of a ``threshold`` layer (as a Thresholding node: the number of thresholds reached plus
    its entry of ``act_vals``, as ``2 * y - 1`` if its entry of ``act_dtypes`` is BIPOLAR) and
    the constants of an ``add`` layer, one per channel or one for all.

    Alternatively the node computes a ``program``: an alkaid ``CombLogic`` traced from a
    whole quantized model (:func:`finn.util.hgq_import.import_hgq_model`), with the data input
    only. Its inputs ``x`` and outputs ``y`` are fixed-point numbers that travel as the
    integers ``x * 2**in_frac`` and ``y * 2**out_frac``.
    """

    def __init__(self, onnx_node: NodeProto, **kwargs: int) -> None:
        """Initialize instance."""
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> NodeAttrTypes:
        """Return nodeattr types."""
        my_attrs: NodeAttrTypes = {
            # elements of an input and an output vector
            "MW": ("i", True, 0),
            "MH": ("i", True, 0),
            "inputDataType": ("s", True, ""),
            "outputDataType": ("s", True, ""),
            # [1] for a single vector, [1, H, W] for the pixels of a feature map
            "numInputVectors": ("ints", False, [1]),
            # "matmul", "threshold" or "add" per layer, in the order of the inputs 1, 2, ...
            "layer_kinds": ("strings", False, []),
            # per threshold layer: the offset of its outputs and its output datatype
            "act_vals": ("ints", False, []),
            "act_dtypes": ("strings", False, []),
            # names of the nodes that were fused, for reports
            "fused_nodes": ("strings", False, []),
            # instead of layers: a program traced by alkaid (finn.custom_op.fpgadataflow.rtl.
            # da_codegen.program_to_string) and the fractional bits of its inputs and outputs
            "program": ("s", False, ""),
            "in_frac": ("i", False, 0),
            "out_frac": ("i", False, 0),
            # threshold layers as a shift with saturation where possible ("auto") or always
            # as comparators ("compare")
            "act_mode": ("s", False, "auto", {"auto", "compare"}),
            # adder graph options, as for MVAU_rtl with mem_mode=internal_embedded
            "da_hard_dc": ("i", False, 2),
            "da_latency_cutoff": ("f", False, 0.0),
            "da_ternary_fuse": ("i", False, 1, {0, 1}),
            # results of the solver: cost, adders, depth, pipeline latency and how each
            # threshold layer was built ("shift" or "compare")
            "da_cost": ("f", False, 0.0),
            "da_luts": ("f", False, 0.0),
            "da_adders": ("i", False, 0),
            "da_depth": ("f", False, 0.0),
            "da_latency_cycles": ("i", False, 0),
            "act_modes": ("strings", False, []),
        }
        my_attrs.update(super().get_nodeattr_types())
        return my_attrs

    @property
    def mw(self) -> int:
        """Get the number of input elements."""
        return cast("int", self.get_nodeattr("MW"))

    @property
    def mh(self) -> int:
        """Get the number of output elements."""
        return cast("int", self.get_nodeattr("MH"))

    @property
    def num_input_vectors(self) -> list[int]:
        """Get the number of input vectors."""
        return cast("list[int]", self.get_nodeattr("numInputVectors"))

    def get_layers(self, model: ModelWrapper) -> "list[FusedLayer]":
        """Return the fused layers with their parameters from the initializers of the model."""
        from finn.custom_op.fpgadataflow.rtl.da_codegen import FusedLayer

        kinds = cast("list[str]", self.get_nodeattr("layer_kinds"))
        act_vals = iter(cast("list[int]", self.get_nodeattr("act_vals")))
        act_dtypes = iter(cast("list[str]", self.get_nodeattr("act_dtypes")))
        layers = []
        for kind, name in zip(kinds, self.onnx_node.input[1:], strict=True):
            params = model.get_initializer(name)
            if kind == "threshold":
                layers.append(FusedLayer(kind, params, next(act_vals), DataType[next(act_dtypes)]))
            elif kind == "add":
                layers.append(FusedLayer(kind, params.reshape(-1)))
            else:
                layers.append(FusedLayer(kind, params))
        return layers

    def infer_node_datatype(self, model: ModelWrapper) -> None:
        """Infer node datatype."""
        node = self.onnx_node
        idt = model.get_tensor_datatype(node.input[0])
        if idt != self.get_input_datatype():
            log.warning(
                f"inputDataType changing for {node.name}: "
                f"{self.get_input_datatype().name} -> {idt.name}"
            )
        self.set_nodeattr("inputDataType", idt.name)
        model.set_tensor_datatype(node.output[0], self.get_output_datatype())

    def verify_node(self) -> list[str]:
        """Verify node."""
        kinds = cast("list[str]", self.get_nodeattr("layer_kinds"))
        info = []
        if self.get_nodeattr("program"):
            if kinds or len(self.onnx_node.input) != 1:
                info.append("a node with a program has no layers")
            return info
        if len(kinds) != len(self.onnx_node.input) - 1:
            info.append(f"{len(kinds)} layer kinds for {len(self.onnx_node.input) - 1} layers")
        thresholds = kinds.count("threshold")
        if len(cast("list[int]", self.get_nodeattr("act_vals"))) != thresholds:
            info.append("one act_val per threshold layer needed")
        if len(cast("list[str]", self.get_nodeattr("act_dtypes"))) != thresholds:
            info.append("one act_dtype per threshold layer needed")
        return info

    def get_input_datatype(self, ind: int = 0) -> BaseDataType:  # noqa: ARG002
        """Return FINN DataType of input."""
        return DataType[cast("str", self.get_nodeattr("inputDataType"))]

    def get_output_datatype(self, ind: int = 0) -> BaseDataType:  # noqa: ARG002
        """Return FINN DataType of output."""
        return DataType[cast("str", self.get_nodeattr("outputDataType"))]

    def get_normal_input_shape(self, ind: int = 0) -> tuple[int, ...]:  # noqa: ARG002
        """Return normal input shape."""
        return (*self.num_input_vectors, self.mw)

    def get_normal_output_shape(self, ind: int = 0) -> tuple[int, ...]:  # noqa: ARG002
        """Return normal output shape."""
        return (*self.num_input_vectors, self.mh)

    def get_folded_input_shape(self, ind: int = 0) -> tuple[int, ...]:  # noqa: ARG002
        """Return folded input shape: a whole input vector per cycle."""
        return (*self.num_input_vectors, 1, self.mw)

    def get_folded_output_shape(self, ind: int = 0) -> tuple[int, ...]:  # noqa: ARG002
        """Return folded output shape: a whole output vector per cycle."""
        return (*self.num_input_vectors, 1, self.mh)

    def get_instream_width(self, ind: int = 0) -> int:
        """Return input stream width; the parameters are not streamed."""
        if ind == 0:
            return self.mw * self.get_input_datatype().bitwidth()
        return 0

    def get_outstream_width(self, ind: int = 0) -> int:  # noqa: ARG002
        """Return output stream width."""
        return self.mh * self.get_output_datatype().bitwidth()

    def get_number_output_values(self) -> int:
        """Return the number of output words: one per input vector."""
        return int(np.prod(self.num_input_vectors))

    def get_exp_cycles(self) -> int:
        """Return the expected cycles per frame: one input vector per cycle."""
        return int(np.prod(self.num_input_vectors))

    def get_op_and_param_counts(self) -> dict[str, int]:
        """Return the parameters of the fused layers (the nonzero ops depend on the weights,
        which the node does not hold)."""
        return {}

    def execute_node(
        self, context: dict[str, np.ndarray], graph: "GraphProto"  # noqa: ARG002
    ) -> None:
        """Execute the fused layers one after the other with numpy."""
        node = self.onnx_node
        kinds = cast("list[str]", self.get_nodeattr("layer_kinds"))
        act_vals = iter(cast("list[int]", self.get_nodeattr("act_vals")))
        act_dtypes = iter(cast("list[str]", self.get_nodeattr("act_dtypes")))
        x = np.asarray(context[node.input[0]], dtype=np.float64)
        program = cast("str", self.get_nodeattr("program"))
        if program:
            in_scale = 2.0 ** -cast("int", self.get_nodeattr("in_frac"))
            out_scale = 2.0 ** cast("int", self.get_nodeattr("out_frac"))
            y = _program(program).predict(x.reshape(-1, self.mw) * in_scale)
            y = np.asarray(y, dtype=np.float64) * out_scale
            context[node.output[0]] = y.astype(np.float32).reshape(self.get_normal_output_shape())
            return
        for kind, name in zip(kinds, node.input[1:], strict=True):
            params = np.asarray(context[name], dtype=np.float64)
            if kind == "matmul":
                x = x @ params
            elif kind == "add":
                x = x + params.reshape(-1)
            else:
                x = multithreshold(x, params, out_bias=next(act_vals), channels_last=True)
                if DataType[next(act_dtypes)] == DataType["BIPOLAR"]:
                    x = 2 * x - 1
        context[node.output[0]] = x.astype(np.float32).reshape(self.get_normal_output_shape())
