# Copyright (C) 2026, Changhong Li
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fuse chains of fully unrolled layers into one node (build option ``fuse_unrolled_layers``)."""

import numpy as np
from onnx import NodeProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from typing import cast

from finn.util.logging import log

THRESHOLD_OPS = ("Thresholding_hls", "Thresholding_rtl")


def _is_unrolled_matmul(node: NodeProto, model: ModelWrapper) -> bool:
    """Return True for an MVAU on the distributed-arithmetic core (fully unrolled)."""
    if node.op_type != "MVAU_rtl":
        return False
    inst = getCustomOp(node)
    return (
        inst.get_nodeattr("mem_mode") == "internal_embedded"
        and inst.calc_wmem() == 1
        and inst.get_nodeattr("noActivation") == 1
        and model.get_initializer(node.input[1]) is not None
    )


def _is_fusable_threshold(node: NodeProto, model: ModelWrapper) -> bool:
    """Return True for a Thresholding node with constant integer-input thresholds."""
    if node.op_type not in THRESHOLD_OPS:
        return False
    inst = getCustomOp(node)
    return (
        model.get_initializer(node.input[1]) is not None
        and inst.get_nodeattr("runtime_writeable_weights") == 0
        and inst.get_nodeattr("mlo_max_iter") == 0
        and inst.get_input_datatype(0).is_integer()
    )


class FuseUnrolledLayers(Transformation):
    """Fuse every chain of consecutive fully unrolled layers into one ``FusedLayers_rtl``.

    A chain starts at an ``MVAU_rtl`` on the distributed-arithmetic core
    (``mem_mode=internal_embedded``, i.e. ``SIMD=MW`` and ``PE=MH``) and takes every following
    node that is such an MVAU or a ``Thresholding`` node with constant thresholds, as long as
    each feeds only the next one. A chain of at least two nodes becomes one node that
    computes all of them in one adder graph: the solver shares subexpressions across the
    layers, the pipeline registers go where the clock target needs them instead of after
    every layer, and the streams, FIFOs and flow control between the layers disappear. A
    threshold layer becomes a shift with saturation if its thresholds are equally spaced by
    a power of two, else comparators. A folded Thresholding node is unrolled by this.

    The fused node is solved right away, so that its cost is known to the estimates.

    Args:
        clk_ns: target clock period, sets the pipeline depth of the fused graph.
        act_mode: ``auto`` (threshold layers as shifts where possible) or ``compare``.
        max_layers: the most nodes per fused node (0: no limit). A fused graph is solved
            as a whole, which takes longer for long chains of large layers.
    """

    def __init__(self, clk_ns: float = 5.0, act_mode: str = "auto", max_layers: int = 0) -> None:
        """Set the clock target, the threshold implementation and the chain limit."""
        super().__init__()
        self.clk_ns = clk_ns
        self.act_mode = act_mode
        self.max_layers = max_layers

    def _chain_from(self, model: ModelWrapper, start: NodeProto) -> list[NodeProto]:
        """Return the chain of fusable nodes that starts at ``start``."""
        chain = [start]
        while not self.max_layers or len(chain) < self.max_layers:
            out = chain[-1].output[0]
            consumers = model.find_consumers(out)
            if len(consumers) != 1 or out in [o.name for o in model.graph.output]:
                break
            nxt = consumers[0]
            if nxt.input[0] != out or not (
                _is_unrolled_matmul(nxt, model) or _is_fusable_threshold(nxt, model)
            ):
                break
            if list(getCustomOp(nxt).get_nodeattr("numInputVectors")) != list(
                getCustomOp(start).get_nodeattr("numInputVectors")
            ):
                break
            chain.append(nxt)
        # a trailing pair of nodes is worth fusing, a lone MVAU is the DA MVAU already
        return chain if len(chain) >= 2 else []

    def _fused_node(self, model: ModelWrapper, chain: list[NodeProto], name: str) -> NodeProto:
        """Return the FusedLayers_rtl node that replaces the chain."""
        kinds, act_vals, act_dtypes = [], [], []
        for node in chain:
            inst = getCustomOp(node)
            if node.op_type == "MVAU_rtl":
                kinds.append("matmul")
            else:
                kinds.append("threshold")
                act_vals.append(int(inst.get_nodeattr("ActVal")))
                act_dtypes.append(cast("str", inst.get_nodeattr("outputDataType")))
        first, last = getCustomOp(chain[0]), getCustomOp(chain[-1])
        out_shape = model.get_tensor_shape(chain[-1].output[0])
        # ONNX cannot store an empty list: a chain of MVAUs only has no activations
        activations = {"act_vals": act_vals, "act_dtypes": act_dtypes} if act_vals else {}
        return helper.make_node(
            "FusedLayers_rtl",
            [chain[0].input[0]] + [node.input[1] for node in chain],
            [chain[-1].output[0]],
            name=name,
            domain="finn.custom_op.fpgadataflow.rtl",
            backend="fpgadataflow",
            MW=int(first.get_nodeattr("MW")),
            MH=int(out_shape[-1]),
            inputDataType=first.get_input_datatype(0).name,
            outputDataType=last.get_output_datatype().name,
            numInputVectors=list(first.get_nodeattr("numInputVectors")),
            layer_kinds=kinds,
            fused_nodes=[node.name for node in chain],
            act_mode=self.act_mode,
            da_hard_dc=int(first.get_nodeattr("da_hard_dc")),
            da_ternary_fuse=int(first.get_nodeattr("da_ternary_fuse")),
            **activations,
        )

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Fuse the chains of the model."""
        fused = 0
        taken: set[str] = set()
        for node in list(model.graph.node):
            if node.name in taken or not _is_unrolled_matmul(node, model):
                continue
            chain = self._chain_from(model, node)
            if not chain:
                continue
            taken.update(n.name for n in chain)
            name = f"FusedLayers_rtl_{fused}"
            while model.get_node_from_name(name) is not None:
                fused += 1
                name = f"FusedLayers_rtl_{fused}"
            new_node = self._fused_node(model, chain, name)
            index = list(model.graph.node).index(chain[0])
            model.graph.node.insert(index, new_node)
            for old in chain:
                model.graph.node.remove(old)
            # the graph holds a copy of the inserted node
            inst = getCustomOp(model.graph.node[index])
            inst.build_core(model, self.clk_ns, name)
            log.info(
                f"{name}: fused {', '.join(n.name for n in chain)}; "
                f"threshold layers as {inst.get_nodeattr('act_modes')}, "
                f"adder graph cost {inst.get_nodeattr('da_cost'):.0f}"
            )
            fused += 1
        if fused:
            # the parameters stay initializers of the fused node; drop tensors of the old
            # intermediate outputs from the value info
            used = {t for n in model.graph.node for t in (*n.input, *n.output)}
            for vi in list(model.graph.value_info):
                if vi.name not in used:
                    model.graph.value_info.remove(vi)
        return model, False


def fused_layers_report(model: ModelWrapper) -> dict[str, dict]:
    """For every FusedLayers node: the fused nodes, how the threshold layers were built and
    the results of the solver."""
    report = {}
    for node in model.get_nodes_by_op_type("FusedLayers_rtl"):
        inst = getCustomOp(node)
        report[node.name] = {
            "fused_nodes": list(inst.get_nodeattr("fused_nodes")),
            "layer_kinds": list(inst.get_nodeattr("layer_kinds")),
            "act_modes": list(inst.get_nodeattr("act_modes")),
            "MW": int(inst.get_nodeattr("MW")),
            "MH": int(inst.get_nodeattr("MH")),
            "da_cost": float(inst.get_nodeattr("da_cost")),
            "da_adders": int(inst.get_nodeattr("da_adders")),
            "da_depth": float(inst.get_nodeattr("da_depth")),
            "da_latency_cycles": int(inst.get_nodeattr("da_latency_cycles")),
            "nonzero_weights": int(
                sum(
                    np.count_nonzero(model.get_initializer(t))
                    for t, k in zip(node.input[1:], inst.get_nodeattr("layer_kinds"), strict=True)
                    if k == "matmul"
                )
            ),
        }
    return report
