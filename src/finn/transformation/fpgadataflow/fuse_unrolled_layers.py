# Copyright (C) 2026, Changhong Li
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fuse chains of fully unrolled layers into one node (build option ``fuse_unrolled_layers``) and
choose the layers worth unrolling for it (build option ``da_mvau_unroll_fused``)."""

import numpy as np
from dataclasses import dataclass, field
from onnx import NodeProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from typing import cast

from finn.custom_op.fpgadataflow.rtl.da_codegen import (
    DA_LUT_PER_COST_BIT,
    FusedLayer,
    fused_cost_estimate,
)
from finn.transformation.fpgadataflow.specialize_layers import (
    SpecializeDAMVAU,
    _mvu_rtl_da_possible,
    lut_equivalents,
)
from finn.util.exception import FINNUserError
from finn.util.logging import log

THRESHOLD_OPS = ("Thresholding_hls", "Thresholding_rtl")
ADD_OPS = ("ElementwiseAdd_hls", "ElementwiseAdd_rtl")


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


def _is_fusable_add(node: NodeProto, model: ModelWrapper) -> bool:
    """Return True for an ElementwiseAdd of one integer constant per channel, such as the bias
    of the last layer, which no thresholds absorb."""
    if node.op_type not in ADD_OPS:
        return False
    inst = getCustomOp(node)
    constant = model.get_initializer(node.input[1])
    return (
        constant is not None
        and inst.lhs_style == "input"
        and constant.size in (1, inst.lhs_shape[-1])
        and constant.size == constant.shape[-1]
        and all(dt.is_integer() for dt in (inst.lhs_dtype, inst.rhs_dtype, inst.out_dtype))
    )


def _input_vectors(node: NodeProto) -> list[int]:
    """Return the shape of the input vectors per frame of a node that can be fused."""
    inst = getCustomOp(node)
    if node.op_type in ADD_OPS:
        return list(inst.lhs_shape[:-1])
    return list(inst.get_nodeattr("numInputVectors"))


class FuseUnrolledLayers(Transformation):
    """Fuse every chain of consecutive fully unrolled layers into one ``FusedLayers_rtl``.

    A chain starts at an ``MVAU_rtl`` on the distributed-arithmetic core
    (``mem_mode=internal_embedded``, i.e. ``SIMD=MW`` and ``PE=MH``) and takes every following
    node that is such an MVAU, a ``Thresholding`` node with constant thresholds or the addition
    of a constant bias, as long as each feeds only the next one. A chain of at least two nodes
    becomes one node that computes all of them in one adder graph: the pipeline registers go
    where the clock target needs them instead of after every layer, logic that does not reach
    an output is removed, and the streams, FIFOs and flow control between the layers
    disappear. A threshold layer becomes a shift with saturation if its thresholds are equally
    spaced by a power of two, else comparators. A folded Thresholding node is unrolled by this.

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
                _is_unrolled_matmul(nxt, model)
                or _is_fusable_threshold(nxt, model)
                or _is_fusable_add(nxt, model)
            ):
                break
            if _input_vectors(nxt) != _input_vectors(start):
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
            elif node.op_type in ADD_OPS:
                kinds.append("add")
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


@dataclass
class _Stage:
    """An MVAU with the Thresholding node and the constant addition behind it, which are folded
    or unrolled together."""

    nodes: list[NodeProto]
    folded: float = 0.0
    """Cost of the nodes as they are: their resources as LUTs and the bits of their streams."""
    fused: float = float("inf")
    """Cost of all of them as part of a fused adder graph, without the streams at its ends."""
    in_bits: int = 0
    """Bits of a whole input vector, the input stream of a fused node that starts here."""
    out_bits: int = 0
    """Bits of a whole output vector, the output stream of a fused node that ends here."""


@dataclass
class _Plan:
    """The cheapest choice for the first stages of a chain, given the form of the last one."""

    cost: float
    unrolled: list[bool] = field(default_factory=list)


class UnrollFusedSegments(Transformation):
    """Unroll the runs of consecutive layers that are cheaper as one fused adder graph.

    ``SpecializeDAMVAU`` with ``da_mvau_unroll`` compares every MVAU on its own with its adder
    graph, and counts the bits of the wide streams that an unrolled layer needs on both sides
    against it. Between two layers that are both unrolled and then fused
    (``FuseUnrolledLayers``) there are no such streams, and the Thresholding node between them
    becomes part of the graph, so that a run of layers can be worth unrolling although none of
    them is alone. This transformation prices the runs as what they become: every stage, an
    MVAU with the Thresholding node behind it, either stays as it is or is part of a fused run,
    and only the two ends of a run pay for the streams of whole vectors. The cheapest choice
    for a chain of stages follows from a pass over the chain (dynamic programming), because the
    cost of an adder graph adds up over its layers.

    The layers chosen become MVAUs on the distributed-arithmetic core here, as with
    ``SpecializeDAMVAU``; ``FuseUnrolledLayers`` fuses them once the folding is final. The
    throughput never gets lower: unrolled layers take one cycle per input vector.

    Args:
        fpgapart: part to estimate the resources for.
        clk_ns: target clock period, for the pipeline of an MVAU that is not fused.
        act_mode: how ``FuseUnrolledLayers`` will build the threshold layers.
        max_nonzeros: the most nonzero weights of a layer to run the solver for.
    """

    def __init__(
        self,
        fpgapart: str,
        clk_ns: float = 5.0,
        act_mode: str = "auto",
        max_nonzeros: int = 16384,
    ) -> None:
        """Set the part, the clock target, the threshold implementation and the limit for the
        solver."""
        super().__init__()
        self.fpgapart = fpgapart
        self.clk_ns = clk_ns
        self.act_mode = act_mode
        self.max_nonzeros = max_nonzeros

    def _stage(self, model: ModelWrapper, mvau: NodeProto) -> _Stage:
        """Return the stage that starts at an MVAU, with the costs of both forms."""
        inst = getCustomOp(mvau)
        nodes = [mvau]
        for fusable in (_is_fusable_threshold, _is_fusable_add):
            behind = self._only_consumer(model, nodes[-1])
            if (
                behind is not None
                and fusable(behind, model)
                and _input_vectors(behind) == _input_vectors(mvau)
            ):
                nodes.append(behind)
        insts = [getCustomOp(n) for n in nodes]
        mw, mh = inst.get_nodeattr("MW"), inst.get_nodeattr("MH")
        stage = _Stage(
            nodes,
            folded=sum(
                lut_equivalents(i.node_res_estimation(self.fpgapart)) + i.get_outstream_width(0)
                for i in insts
            )
            + inst.get_instream_width(0),
            in_bits=mw * inst.get_input_datatype(0).bitwidth(),
            out_bits=mh * insts[-1].get_output_datatype().bitwidth(),
        )
        possible, reason = _mvu_rtl_da_possible(mvau, model)
        if possible and inst.get_nodeattr("mem_mode") not in (
            "internal_embedded",
            "internal_decoupled",
        ):
            possible, reason = False, "its weights are not on-chip constants"
        if not possible:
            log.info(f"{mvau.name}: not considered for a fused adder graph since {reason}.")
            return stage
        weights = model.get_initializer(mvau.input[1])
        nonzeros = int(np.count_nonzero(weights))
        if nonzeros > self.max_nonzeros:
            log.info(
                f"{mvau.name}: not considered for a fused adder graph, its {nonzeros} nonzero "
                f"weights are more than {self.max_nonzeros}."
            )
            return stage
        layers = [FusedLayer("matmul", weights)]
        for node, behind in zip(nodes[1:], insts[1:], strict=True):
            params = model.get_initializer(node.input[1])
            if node.op_type in ADD_OPS:
                layers.append(FusedLayer("add", params.reshape(-1)))
            else:
                act_val = int(behind.get_nodeattr("ActVal"))
                odt = behind.get_output_datatype()
                layers.append(FusedLayer("threshold", params, act_val, odt))
        try:
            # runs the solver: the cost of the adder graph
            estimate = fused_cost_estimate(
                layers, inst.get_input_datatype(0), mw, act_mode=self.act_mode
            )
        except FINNUserError as e:
            log.info(f"{mvau.name}: not considered for a fused adder graph: {e}")
            return stage
        stage.fused = estimate["da_cost"] * DA_LUT_PER_COST_BIT
        return stage

    @staticmethod
    def _only_consumer(model: ModelWrapper, node: NodeProto) -> NodeProto | None:
        """Return the node that alone reads the output of ``node`` as its data input."""
        out = node.output[0]
        consumers = model.find_consumers(out)
        if (
            len(consumers) != 1
            or consumers[0].input[0] != out
            or out in [o.name for o in model.graph.output]
        ):
            return None
        return consumers[0]

    def _chains(self, model: ModelWrapper) -> list[list[_Stage]]:
        """Return the chains of stages that directly follow each other."""
        chains: list[list[_Stage]] = []
        ends: dict[str, int] = {}  # output tensor of the last node of a chain: its index
        for node in model.graph.node:
            if node.op_type not in ("MVAU_hls", "MVAU_rtl"):
                continue
            stage = self._stage(model, node)
            index = ends.pop(node.input[0], None)
            if index is not None:
                before = chains[index][-1].nodes[-1]
                same_frames = _input_vectors(before) == _input_vectors(node)
                if not same_frames or self._only_consumer(model, before) is None:
                    index = None
            if index is None:
                index = len(chains)
                chains.append([])
            chains[index].append(stage)
            ends[stage.nodes[-1].output[0]] = index
        return chains

    @staticmethod
    def choose(chain: list[_Stage]) -> tuple[list[bool], float]:
        """Return for every stage of a chain whether it is unrolled into a fused run, and the
        cost of this choice."""
        folded, fused = _Plan(0.0), _Plan(float("inf"))
        out_bits = 0
        for stage in chain:
            # the run before this stage ends here, or goes on into it
            closed = _Plan(fused.cost + out_bits, fused.unrolled)
            before = min(folded, closed, key=lambda plan: plan.cost)
            opened = _Plan(before.cost + stage.in_bits, before.unrolled)
            run = min(fused, opened, key=lambda plan: plan.cost)
            folded = _Plan(before.cost + stage.folded, [*before.unrolled, False])
            fused = _Plan(run.cost + stage.fused, [*run.unrolled, True])
            out_bits = stage.out_bits
        best = min(folded, _Plan(fused.cost + out_bits, fused.unrolled), key=lambda p: p.cost)
        return best.unrolled, best.cost

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Unroll the MVAUs of the runs that are cheaper fused."""
        for chain in self._chains(model):
            unrolled, cost = self.choose(chain)
            as_is = sum(stage.folded for stage in chain)
            names = [stage.nodes[0].name for stage in chain]
            if not any(unrolled):
                log.info(f"{', '.join(names)}: kept as folded, {as_is:.0f} LUT equivalents.")
                continue
            runs = [n for n, u in zip(names, unrolled, strict=True) if u]
            log.info(
                f"{', '.join(runs)}: unrolling for fused adder graphs, {cost:.0f} instead of "
                f"{as_is:.0f} LUT equivalents for {', '.join(names)}."
            )
            for i, stage in enumerate(chain):
                node = stage.nodes[0]
                if not unrolled[i] or _is_unrolled_matmul(node, model):
                    continue
                new_node, new_inst = SpecializeDAMVAU.da_variant(node)
                new_inst.set_nodeattr("PE", new_inst.get_nodeattr("MH"))
                new_inst.set_nodeattr("SIMD", new_inst.get_nodeattr("MW"))
                alone = not any(unrolled[j] for j in (i - 1, i + 1) if 0 <= j < len(chain))
                if alone and len(stage.nodes) == 1:
                    # stays an MVAU: its cost has to be known to the estimates
                    new_inst.prepare_da_solution(model, self.clk_ns)
                index = list(model.graph.node).index(node)
                model.graph.node.insert(index, new_node)
                model.graph.node.remove(node)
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
