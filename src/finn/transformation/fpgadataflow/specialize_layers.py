# Copyright (C) 2023, Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Transformations for specializing FINN layers to HLS or RTL implementations.

This module provides functionality to automatically select and specialize FINN dataflow
layers to their optimal hardware implementation variants (HLS or RTL) based on FPGA
target, layer constraints, and user preferences.
"""

import math
import numpy as np
from onnx import NodeProto, helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.base import Transformation
from qonnx.transformation.general import GiveUniqueNodeNames
from typing import TYPE_CHECKING, Any, Literal, cast

from finn.custom_op.fpgadataflow.hls import custom_op as hls_variants
from finn.custom_op.fpgadataflow.rtl import custom_op as rtl_variants
from finn.util.basic import get_dsp_block, get_dsp_datapath_limits, is_versal
from finn.util.exception import FINNConfigurationError, FINNUnsupportedOpError, FINNUserError
from finn.util.lane_nm import find_lane_nm
from finn.util.logging import log
from finn.util.sfcsr import (
    cheapest_sfcsr_folding,
    lane_block_order,
    sfcsr_group_beats,
    sfcsr_windows,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from collections.abc import Callable

    from finn.custom_op.fpgadataflow.hwcustomop import HWCustomOp
    from finn.custom_op.fpgadataflow.rtl.matrixvectoractivation_rtl import MVAU_rtl


def _determine_impl_style(
    node: NodeProto, fpgapart: str, model: ModelWrapper
) -> Literal["hls", "rtl"]:
    """Determine the optimal implementation style (HLS or RTL) for a given node.

    Analyzes node constraints, FPGA capabilities, and user preferences to select
    the best hardware implementation variant for a dataflow layer.
    """
    optype = node.op_type

    # check if there is an HLS or RTL variant or both
    hls_variant = optype + "_hls" in hls_variants.keys()
    rtl_variant = optype + "_rtl" in rtl_variants.keys()

    # check if user has specified a preferred_impl_style
    node_inst = cast("HWCustomOp", getCustomOp(node))
    impl_style = node_inst.get_nodeattr("preferred_impl_style")

    # if impl_style not set, for "simple" layers always try
    # to use rtl variant if available
    if impl_style == "":
        if rtl_variant:
            if optype == "MVAU":
                if node_inst.get_nodeattr("mem_mode") == "internal_embedded":
                    # the RTL variant with embedded weights is the distributed-arithmetic
                    # core, which is opt-in (preferred_impl_style="rtl") for now
                    da_possible, _ = _mvu_rtl_da_possible(node, model)
                    if da_possible:
                        log.info(
                            f"{node.name}: mem_mode=internal_embedded qualifies for the "
                            "distributed-arithmetic RTL MVU; set preferred_impl_style to "
                            "'rtl' (with SIMD=MW, PE=MH) to use it instead of the HLS MVAU."
                        )
                    return "hls"
                idt = node_inst.get_input_datatype(0)
                wdt = node_inst.get_input_datatype(1)
                inp_width_fit = idt.bitwidth() >= 4
                weight_width_fit = wdt.bitwidth() >= 4
                if inp_width_fit and weight_width_fit and _mvu_rtl_possible(node, fpgapart, model):
                    return "rtl"
                return "hls"
            if optype == "VVAU":
                idt = node_inst.get_input_datatype(0)
                wdt = node_inst.get_input_datatype(1)
                inp_width_fit = idt.bitwidth() >= 4
                weight_width_fit = wdt.bitwidth() >= 4
                if inp_width_fit and weight_width_fit and _vvu_rtl_possible(node, fpgapart):
                    return "rtl"
                return "hls"
            if optype in ["ElementwiseAdd", "ElementwiseSub", "ElementwiseMul"]:
                if _elementwise_rtl_possible(node, fpgapart):
                    return "rtl"
                return "hls"
            if optype == "LayerNorm":
                if _layernorm_rtl_possible(node, fpgapart):
                    return "rtl"
                return "hls"
            if optype == "PWPolyF":
                _pwpolyf_rtl_possible(node, fpgapart)
                return "rtl"
            if optype == "HWSoftmax":
                if _softmax_rtl_possible(node, fpgapart):
                    return "rtl"
                return "hls"
            if optype == "Requant":
                if _requant_rtl_possible(node, fpgapart):
                    return "rtl"
                return "hls"
            return "rtl"
        # but if no rtl variant, set impl_style to hls
        if hls_variant:
            return "hls"
        # if there is neither an rtl nor hls variant
        # throw error
        raise FINNUnsupportedOpError(
            f"""Node {node.name} with optype {optype} has no hw implementation variant)""",
            node_name=node.name,
            op_type=optype,
        )

    # check if user setting can be fulfilled
    # otherwise change impl_style
    if impl_style == "hls":
        if hls_variant:
            return "hls"
        if rtl_variant:
            if optype == "PWPolyF":
                _pwpolyf_rtl_possible(node, fpgapart)
            warn_str = f"""There is no HLS variant of {node.op_type}. Node {node.name} will
                        automatically be set to RTL variant."""
            log.warning(warn_str)
            return "rtl"
        raise FINNUnsupportedOpError(
            f"""Node {node.name} with optype {optype} has no hw implementation variant)""",
            node_name=node.name,
            op_type=optype,
        )
    if impl_style == "rtl":
        if optype == "MVAU":
            if node_inst.get_nodeattr("mem_mode") == "internal_embedded":
                da_possible, reason = _mvu_rtl_da_possible(node, model)
                if da_possible:
                    return "rtl"
                raise FINNUserError(
                    f"{node.name}: preferred_impl_style='rtl' with mem_mode="
                    "'internal_embedded' selects the distributed-arithmetic RTL MVU, "
                    f"but {reason}. Fix the configuration or use preferred_impl_style="
                    "'hls' for the HLS MVAU with embedded weights."
                )
            if _mvu_rtl_possible(node, fpgapart, model):
                return "rtl"
            warn_str = f"""There is no RTL variant for {node.name}. The node will automatically be
                        set to HLS variant. Please check the bit-widths to be <= 8 and ensure the
                        thresholds are implemented as standalone layer"""
            log.warning(warn_str)
            return "hls"
        if optype == "VVAU":
            if _vvu_rtl_possible(node, fpgapart):
                return "rtl"
            warn_str = f"""There is no RTL variant for {node.name}. The node will automatically be
                        set to HLS variant. Please check the bit-widths to be <= 8 and ensure the
                        thresholds are implemented as standalone layer. Note that the RTL-variant
                        of this layer is only supported on Versal boards"""
            log.warning(warn_str)
            return "hls"

        if optype == "PWPolyF":
            _pwpolyf_rtl_possible(node, fpgapart)
            return "rtl"
        if optype == "LayerNorm":
            if _layernorm_rtl_possible(node, fpgapart):
                return "rtl"
            warn_str = f"""There is no RTL variant for {node.name}. The node will automatically be
                        set to HLS variant. The RTL Layernorm layer currently only supports
                        float32 inputs and uses DSP58, so only versal devices supported."""
            log.warning(warn_str)
            return "hls"
        if optype == "HWSoftmax":
            if _softmax_rtl_possible(node, fpgapart):
                return "rtl"
            warn_str = f"""There is no RTL variant for {node.name}. The node will automatically be
                        set to HLS variant. The RTL SoftMax layer uses DSPFP32, so only
                        versal devices are supported."""
            log.warning(warn_str)
            return "hls"
        if optype in ["ElementwiseAdd", "ElementwiseSub", "ElementwiseMul"]:
            if _elementwise_rtl_possible(node, fpgapart):
                return "rtl"
            warn_str = f"""There is no RTL variant for {node.name}. The node will automatically be
                        set to HLS variant. The RTL Elementwise layers use DSP58 and require
                        Versal devices. For int/int, both operand widths and signedness must
                        match, and MUL width is limited by DSP58 capacity."""
            log.warning(warn_str)
            return "hls"
        if optype == "Requant":
            if _requant_rtl_possible(node, fpgapart):
                return "rtl"
            warn_str = f"""There is no RTL variant for {node.name}. The node will automatically be
                        set to HLS variant. The RTL Requant layers currently only supports
                        integer inputs and non-narrow quantization."""
            log.warning(warn_str)
            return "hls"

        if rtl_variant:
            return "rtl"
        if hls_variant:
            warn_str = f"""There is no RTL variant of {node.op_type}. Node {node.name} will
                        automatically be set to HLS variant."""
            log.warning(warn_str)
            return "hls"
        raise FINNUnsupportedOpError(
            f"""Node {node.name} with optype {optype} has no hw implementation variant)""",
            node_name=node.name,
            op_type=optype,
        )
    raise FINNConfigurationError(
        f"""Invalid value for attribute preferred_impl_style! Is currently set to: {impl_style}
            has to be set to one of the following value ("hls", "rtl")"""
    )


def _mvu_rtl_da_possible(n: NodeProto, model: ModelWrapper) -> tuple[bool, str]:
    """Check the folding-independent requirements of the distributed-arithmetic
    RTL MVU (MVAU_rtl with mem_mode=internal_embedded, constant weights compiled
    into a pipelined adder graph).

    Returns (True, "") or (False, reason). The remaining requirement, SIMD=MW and
    PE=MH, depends on the folding configuration that is applied after
    specialization and is therefore checked at code generation time.
    """
    node_inst = getCustomOp(n)
    checks = [
        (node_inst.get_nodeattr("noActivation") == 1, "it requires standalone thresholds"),
        (node_inst.get_nodeattr("binaryXnorMode") == 0, "it does not support binaryXnorMode"),
        (model.get_initializer(n.input[1]) is not None, "it requires static weights"),
        (
            node_inst.get_nodeattr("runtime_writeable_weights") == 0,
            "it does not support runtime_writeable_weights",
        ),
        (node_inst.get_nodeattr("resType") != "dsp", "it is LUT-only (resType='dsp' set)"),
        (node_inst.get_nodeattr("TH") == 1, "it does not support tiling (TH>1)"),
        (node_inst.get_nodeattr("mlo_max_iter") == 0, "it cannot stream per-iteration weights"),
        (node_inst.get_nodeattr("pumpedMemory") == 0, "it does not support clock pumping"),
        (
            node_inst.get_input_datatype(0).is_integer()
            and node_inst.get_input_datatype(1).is_integer(),
            "it supports integer datatypes only",
        ),
        (
            node_inst.get_input_datatype(1).bitwidth() <= 24,
            "it supports weights of at most 24 bits",
        ),
    ]
    for ok, reason in checks:
        if not ok:
            return False, reason
    return True, ""


def _mvu_rtl_possible(n: NodeProto, fpgapart: str, model: ModelWrapper) -> bool:
    """Check whether the RTL-based MVU implementation is supported for given node.

    RTL-MVU constraints:
    - No embedded thresholding and no binary XNOR mode
    - Signed weights of at least 2 bit; DSP48E1 additionally requires narrow-range weights
    - Activations of at least 2 bit
    - Activation, weight and accumulator widths must fit the DSP datapath of the
      target FPGA part (see get_dsp_datapath_limits), otherwise the HLS MVU is used
    """
    node_inst = cast("HWCustomOp", getCustomOp(n))
    # first check if no Activation or binary xnor mode and return False
    # immediately if one of them is True
    no_activation = node_inst.get_nodeattr("noActivation") == 0
    not_binaryxnor_mode = node_inst.get_nodeattr("binaryXnorMode") == 1
    if no_activation or not_binaryxnor_mode:
        return False

    # check if weights are signed, if not return False
    wdt = node_inst.get_input_datatype(1)
    if not wdt.signed():
        return False

    # check which dsp block is available on fpga
    dsp_block = get_dsp_block(fpgapart)
    # check if weights are narrow
    weights = cast("npt.NDArray[Any] | None", model.get_initializer(n.input[1]))
    # if dynamic input, set minimum of weights to wdt.min()
    # otherwise set it to the minimum value in the weight matrix
    weights_min = wdt.min() if weights is None else np.min(weights)
    narrow_weights = weights_min != wdt.min()
    # if non narrow weights and only DSP48E1 available return False
    if not narrow_weights and dsp_block == "DSP48E1":
        return False

    # if none of the above constraints have been triggered
    # we now check if input and weight data types are in range
    # we only use rtl mvau if the dtypes are at least 2 bit
    idt = node_inst.get_input_datatype()
    inp_width_in_range = idt.bitwidth() >= 2
    weight_width_in_range = wdt.bitwidth() >= 2

    # the DSP-based RTL MVU also has an upper bound on the activation, weight and
    # accumulator widths given by the target DSP datapath; widths beyond that would
    # be silently truncated, so fall back to the (unbounded) HLS MVU instead
    max_act, max_weight, max_acc = get_dsp_datapath_limits(dsp_block)
    acc_width = node_inst.get_output_datatype().bitwidth()
    # activations sit in the signed B datapath; unsigned activations cost one extra
    # bit, so the effective width must stay strictly below the B datapath width
    signed_act = 1 if idt.signed() else 0
    act_fits = (idt.bitwidth() - signed_act) < max_act
    widths_in_range = act_fits and wdt.bitwidth() <= max_weight and acc_width <= max_acc

    return inp_width_in_range and weight_width_in_range and widths_in_range


def _vvu_rtl_possible(n: NodeProto, fpgapart: str) -> bool:
    """Check whether RTL-based VVU implementation is supported for given node.

    RTL-VVU constraints:
    - Only supported on Versal DSP58
    - Supports up to 8sx9s inputs (8-bit signed weights x 9-bit signed or 8-bit activations)
    - No embedded thresholding functionality supported
    """
    node_inst = cast("HWCustomOp", getCustomOp(n))
    if not node_inst.get_nodeattr("noActivation"):
        return False
    if not is_versal(fpgapart):
        return False

    idt = node_inst.get_input_datatype(0)
    wdt = node_inst.get_input_datatype(1)
    in_width_in_range = (idt.bitwidth() <= 8) or (idt.bitwidth() == 9 and idt.min() < 0)
    weight_width_in_range = wdt.bitwidth() <= 8
    signed_weights = wdt.min() < 0

    return in_width_in_range and weight_width_in_range and signed_weights


def _elementwise_rtl_possible(n: NodeProto, fpgapart: str) -> bool:
    """Check whether RTL-based ElementwiseOp is possible.
    Only supports float/float and int/float paths on Versal.
    Int/int uses HLS to avoid bitwidth mismatch issues after MinimizeBitWidth."""
    if not is_versal(fpgapart):
        return False

    node_inst = cast("HWCustomOp", getCustomOp(n))
    lhs_dtype = node_inst.get_input_datatype(0)
    rhs_dtype = node_inst.get_input_datatype(1)

    lhs_float = lhs_dtype == "FLOAT32"
    rhs_float = rhs_dtype == "FLOAT32"

    # Only use RTL for float/float or int/float scenarios
    # Int/int defaults to HLS to avoid bitwidth mismatch after MinimizeBitWidth
    if not lhs_float and not rhs_float:
        return False

    # Float inputs must be FLOAT32 (not FLOAT16 etc.)
    if lhs_float and lhs_dtype != "FLOAT32":
        return False
    if rhs_float and rhs_dtype != "FLOAT32":
        return False

    lhs_style = node_inst.get_nodeattr("lhs_style")
    rhs_style = node_inst.get_nodeattr("rhs_style")

    # Both const makes no sense for streaming
    if lhs_style == "const" and rhs_style == "const":
        return False

    # Check shape constraints for input/const mode
    lhs_shape = cast("list[int]", node_inst.get_nodeattr("lhs_shape"))
    out_shape = cast("list[int]", node_inst.get_nodeattr("out_shape"))
    if lhs_style == "input" and list(lhs_shape) != list(out_shape):
        return False

    # Broadcasting check for const side
    if rhs_style == "const":
        rhs_shape = cast("list[int]", node_inst.get_nodeattr("rhs_shape"))
        if len(rhs_shape) != len(out_shape) and len(rhs_shape) != len(out_shape) - 1:
            for dim_c, dim_o in zip(rhs_shape, out_shape[-len(rhs_shape) :], strict=False):
                if dim_c != 1 and dim_c != dim_o:
                    return False

    return True


def _layernorm_rtl_possible(n: NodeProto, fpgapart: str) -> bool:
    """Check whether RTL-based Layernorm is supported
    Currently, we only support float32 inputs and versal fabric."""
    if not is_versal(fpgapart):
        return False
    node_inst = cast("HWCustomOp", getCustomOp(n))
    idt = node_inst.get_input_datatype(0)
    return idt == "FLOAT32"


def _pwpolyf_rtl_possible(n: NodeProto, fpgapart: str) -> bool:
    """Check whether the PWPolyF node can be specialized: PWPolyF uses the Versal DSPFP32
    primitive, so only Versal devices are supported (raises otherwise)."""
    if not is_versal(fpgapart):
        raise FINNUserError(
            f"PWPolyF node {n.name} cannot be specialized for FPGA part {fpgapart}. "
            "PWPolyF_rtl uses the Versal DSPFP32 primitive and is only supported "
            "on Versal devices."
        )
    return True


def _softmax_rtl_possible(_n: NodeProto, fpgapart: str) -> bool:
    """Check whether RTL-based SoftMax is supported.
    The RTL softmax core uses DSPFP32, so only Versal devices are supported."""
    return is_versal(fpgapart)


def _requant_rtl_possible(n: NodeProto, _fpgapart: str) -> bool:
    """Check whether RTL-based Requant is supported
    RTL Requant requires:
    - Integer input (not float)
    - Full range (narrow=0)."""
    node_inst = cast("HWCustomOp", getCustomOp(n))
    idt = node_inst.get_input_datatype(0)
    narrow = node_inst.get_nodeattr("narrow")
    # RTL backend works with integer inputs and full range
    return idt.is_integer() and narrow == 0


class SpecializeLayers(Transformation):
    """Specialize all layers to either HLS or RTL variants."""

    def __init__(self, fpgapart: str) -> None:
        """Initialize the SpecializeLayers transformation.

        Args:
            fpgapart: Target FPGA part string for implementation selection
        """
        super().__init__()
        self.fpgapart = fpgapart

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Apply layer specialization transformation to model.

        Converts all dataflow layers to their optimal HLS or RTL implementation
        variants based on target FPGA and layer constraints.
        """
        graph = model.graph
        node_ind = 0
        graph_modified = False
        for node in graph.node:
            # Skip nodes that are not hw layers
            if node.domain != "finn.custom_op.fpgadataflow":
                continue
            # For shuffle nodes the specialisation happens after
            # the ShuffleDecomposition transformation with a
            # dedicated InferInnerOuterShuffle transformation
            if node.op_type == "Shuffle":
                continue
            node_ind += 1
            impl_style = _determine_impl_style(node, self.fpgapart, model)
            optype = node.op_type + "_" + impl_style

            new_node = helper.make_node(
                optype,
                node.input,
                node.output,
                domain="finn.custom_op.fpgadataflow." + impl_style,
            )
            # add all attributes
            for attribute in node.attribute:
                if attribute.name != "preferred_impl_style":
                    new_node.attribute.append(attribute)
            graph.node.insert(node_ind, new_node)
            # remove old nodes
            graph.node.remove(node)
            graph_modified = True

        if graph_modified:
            # update node names to reflect new op types
            model = model.transform(GiveUniqueNodeNames())

        return (model, graph_modified)


class SpecializeDAMVAU(Transformation):
    """Switch fully unrolled MVAU layers to the distributed-arithmetic RTL MVU.

    Runs after the folding has been decided (build option ``enable_da_mvau``):
    every ``MVAU_hls``/``MVAU_rtl`` node that the folding already implements with
    ``SIMD = MW`` and ``PE = MH`` and that meets the constraints of the DA core
    (standalone thresholds, static integer weights, no XNOR mode, tiling, pumping
    or explicit ``resType="dsp"``) is replaced by an ``MVAU_rtl`` with
    ``mem_mode="internal_embedded"`` and ``resType="lut"``, i.e. its constant
    weight matrix is compiled into an adder graph instead of a MAC array. The
    folding is never changed, so designs do not grow by enabling the option.

    With ``unroll_fpgapart`` (build option ``da_mvau_unroll``, for a folding derived
    from ``target_fps``) a folded layer is unrolled into the DA core as well if that is
    estimated to take fewer resources than the layer as it is. A zero weight costs
    nothing in an adder graph, so that a layer with few nonzero weights can be smaller
    fully unrolled than folded, without a weight memory and with one cycle per input
    vector. The solver, which takes seconds for some thousand nonzero weights, gives the
    cost of the adder graph before any synthesis; the resources of both variants are
    compared as :func:`lut_equivalents`, together with the bits of their input and
    output streams, which the neighbouring layers have to be adapted to. Layers with
    more than ``max_nonzeros`` nonzero weights are not tried.
    """

    def __init__(
        self,
        unroll_fpgapart: str | None = None,
        clk_ns: float | None = None,
        max_nonzeros: int = 16384,
    ) -> None:
        """Set the part to estimate resources for if folded layers may be unrolled, the
        clock period their adder graphs are pipelined for and the largest number of
        nonzero weights to run the solver for."""
        super().__init__()
        self.unroll_fpgapart = unroll_fpgapart
        self.clk_ns = clk_ns
        self.max_nonzeros = max_nonzeros

    @staticmethod
    def da_variant(node: NodeProto) -> tuple[NodeProto, "MVAU_rtl"]:
        """Return the DA variant of an MVAU node and its instance."""
        new_node = helper.make_node(
            "MVAU_rtl",
            node.input,
            node.output,
            domain="finn.custom_op.fpgadataflow.rtl",
            name=node.name,
        )
        allowed = set(rtl_variants["MVAU_rtl"](new_node).get_nodeattr_types().keys())
        for attribute in node.attribute:
            if attribute.name in allowed:
                new_node.attribute.append(attribute)
        # set the attributes before inserting: the graph stores a copy of the node
        new_inst = cast("MVAU_rtl", getCustomOp(new_node))
        new_inst.set_nodeattr("mem_mode", "internal_embedded")
        new_inst.set_nodeattr("resType", "lut")
        new_inst.set_nodeattr("weight_format", "dense")
        new_inst.set_nodeattr("sfcsr_regroup", 0)
        return new_node, new_inst

    def _unrolled(self, node: NodeProto, model: ModelWrapper) -> NodeProto | None:
        """Return the DA variant of a folded layer with the layer fully unrolled if that
        is estimated to take fewer resources, or None to keep the layer as it is."""
        fpgapart = cast("str", self.unroll_fpgapart)
        node_inst = cast("HWCustomOp", getCustomOp(node))
        nonzeros = int(np.count_nonzero(model.get_initializer(node.input[1])))
        if nonzeros > self.max_nonzeros:
            log.info(
                f"{node.name}: keeping the folded {node.op_type}, its {nonzeros} nonzero "
                f"weights are more than the {self.max_nonzeros} an adder graph is tried for."
            )
            return None
        new_node, new_inst = self.da_variant(node)
        new_inst.set_nodeattr("PE", new_inst.get_nodeattr("MH"))
        new_inst.set_nodeattr("SIMD", new_inst.get_nodeattr("MW"))
        try:
            # runs the solver: the cost of the adder graph
            new_inst.prepare_da_solution(model, self.clk_ns)
        except FINNUserError as e:
            log.info(f"Keeping the folded {node.op_type}: {e}")
            return None

        def estimate(inst: "HWCustomOp") -> tuple[float, dict]:
            """Return the resources of a variant and its streams as LUTs."""
            resources = inst.node_res_estimation(fpgapart)
            streams = inst.get_instream_width(0) + inst.get_outstream_width(0)
            return lut_equivalents(resources) + streams, resources

        folded_luts, folded = estimate(node_inst)
        unrolled_luts, unrolled = estimate(new_inst)
        summary = (
            f"an adder graph of its {nonzeros} nonzero weights takes an estimated "
            f"{unrolled['LUT']:.0f} LUTs, the layer with PE={node_inst.get_nodeattr('PE')}, "
            f"SIMD={node_inst.get_nodeattr('SIMD')} {folded['LUT']:.0f} LUTs, "
            f"{folded['BRAM_18K']:.0f} RAMB18s and {folded['DSP']:.0f} DSPs"
        )
        if unrolled_luts >= folded_luts:
            log.info(f"{node.name}: keeping the folded {node.op_type}: {summary}.")
            return None
        log.info(f"{node.name}: unrolling the {node.op_type} into the DA core: {summary}.")
        return new_node

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Replace eligible fully unrolled MVAU nodes by the DA variant."""
        graph = model.graph
        graph_modified = False
        for node_ind, node in enumerate(list(graph.node)):
            if node.op_type not in ("MVAU_hls", "MVAU_rtl"):
                continue
            node_inst = getCustomOp(node)
            if (
                node_inst.get_nodeattr("mem_mode") == "internal_embedded"
                and node.op_type == "MVAU_rtl"
            ):
                continue  # already the DA core
            unrolled = node_inst.calc_wmem() == 1
            if not unrolled and self.unroll_fpgapart is None:
                log.info(
                    f"{node.name}: keeping the {node.op_type} since the folding "
                    f"(SIMD={node_inst.get_nodeattr('SIMD')}, PE={node_inst.get_nodeattr('PE')}) "
                    "does not unroll the weight matrix fully."
                )
                continue
            if node_inst.get_nodeattr("mem_mode") not in (
                "internal_embedded",
                "internal_decoupled",
            ):
                log.info(
                    f"{node.name}: keeping the {node.op_type} since its weights are not "
                    f"on-chip constants (mem_mode={node_inst.get_nodeattr('mem_mode')})."
                )
                continue
            da_possible, reason = _mvu_rtl_da_possible(node, model)
            if not da_possible:
                log.info(f"{node.name}: keeping the {node.op_type} since {reason}.")
                continue
            if unrolled:
                new_node, new_inst = self.da_variant(node)
                log.info(
                    f"{node.name}: using the distributed-arithmetic RTL MVU "
                    f"(MW={new_inst.get_nodeattr('MW')}, MH={new_inst.get_nodeattr('MH')})."
                )
            else:
                new_node = self._unrolled(node, model)
                if new_node is None:
                    continue
            graph.node.insert(node_ind, new_node)
            graph.node.remove(node)
            graph_modified = True
        return (model, graph_modified)


# A RAMB18 and a URAM counted in LUTs, to compare the estimated resources of the dense and
# the sparse variant of a layer by a single figure: as distributed RAM a LUT holds 64 bits,
# a RAMB18 holds 18 kbit and a URAM 288 kbit
BRAM18_IN_LUTS = 288
URAM_IN_LUTS = 16 * BRAM18_IN_LUTS


def lut_equivalents(resources: dict[str, int | float]) -> float:
    """Return the LUTs and the memories of a resource estimate as LUTs."""
    return (
        resources.get("LUT", 0)
        + BRAM18_IN_LUTS * resources.get("BRAM_18K", 0)
        + URAM_IN_LUTS * resources.get("URAM", 0)
    )


class SpecializeSparseMVAU(Transformation):
    """Switch folded MVAU layers with sparse weights to the sparse RTL MVU.

    Runs after the folding has been decided (build option ``enable_sparse_mvau``): every
    ``MVAU_hls``/``MVAU_rtl`` node that meets the constraints of the sparse core (weights in
    an on-chip memory, standalone thresholds, static integer weights other than BIPOLAR,
    integer or BIPOLAR activations, no runtime writeable weights, tiling, pumping or loop
    body) is replaced by an ``MVAU_rtl`` with ``weight_format="sfcsr"`` if that pays off.

    The sparse core takes the larger of the MW/SIMD input words and the SF-CSR beats of the
    weights in cycles per input vector, the dense schedule (MH/PE) * (MW/SIMD). What a layer
    gains is measured as the ratio of multiplier time, the product of the PE x SIMD
    multipliers and the cycles per input vector, of the dense layer to that of the sparse
    one. A layer is switched if it gains at least ``min_speedup``.

    Without ``target_cycles_per_frame`` the folding is never changed: the gain is how many
    times faster the layer gets, and a layer that is not folded along its outputs (PE = MH)
    is never switched.

    With ``target_cycles_per_frame`` the sparse variant is folded anew, with SIMD limited
    like in ``SetFolding`` by ``mvau_wwidth_max``. The gain is then mostly how many times
    fewer multipliers the layer needs for the same throughput. A layer that no folding
    brings within the cycles keeps its folding.

    * Without ``fpgapart`` it gets the folding with the fewest multipliers that keeps the
      layer within these cycles per frame (:func:`finn.util.sfcsr.cheapest_sfcsr_folding`).
    * With ``fpgapart`` the resources are estimated. Fewer multipliers do not always make a
      layer smaller: every weight is stored with the index of its input word, and every
      slot reads the input words from a memory. Only foldings that gain ``min_speedup``
      and are not estimated to need more resources than the layer as it is are considered:
      neither more LUTs and memories, counted as :func:`lut_equivalents`, nor more DSPs.
      The sparse variant gets the one with the lowest estimate, and the layer is kept as
      it is if there is none.

    With ``regroup`` the rows of a layer are computed in regrouped row groups wherever that
    takes fewer beats (``sfcsr_regroup``, :func:`finn.util.sfcsr.sfcsr_row_groups`): rows
    with many nonzero weights then share a row group instead of every row group waiting
    for its fullest row.

    With ``reorder`` a layer whose weights hold N:M along the lanes at a stride S with groups
    of M, N at most M / 2 (:func:`finn.util.lane_nm.find_lane_nm`), may reorder its inputs at
    a SIMD that is a
    multiple of S, so that every slot stays full (``sfcsr_reorder``,
    :func:`finn.util.sfcsr.lane_block_order`). A folding is judged with the inputs in their
    order and reordered, and the cheaper is taken; without ``target_cycles_per_frame`` the
    inputs are reordered if that takes fewer beats.

    With ``lutram_depth`` a sparse layer whose weights take at most that many words holds them
    in distributed RAM (``ram_style``), unless the layer asks for a certain memory. The weight
    memory is as deep as the layer has cycles per input vector, so that fast layers have
    shallow memories, and with ``ram_style`` "auto" synthesis puts them into block RAM from 28
    words on if they are wide (:func:`finn.custom_op.fpgadataflow.memstream.memstream_in_lutram`),
    although a block RAM is paid for 512 words and a LUT holds 64 bits. The estimates count the
    memory that is requested, so that a layer is not folded less to avoid the block RAM.

    With ``short_index`` and estimates a folding is judged with every window its weights may
    be indexed within (:func:`finn.util.sfcsr.sfcsr_windows`) and gets the cheapest. A short
    window makes the weight memory narrow and deep and a long one wide and shallow, and which
    of the two costs less depends on the memory, not on the number of bits. More cycles then
    never make the estimate of a layer larger.
    """

    def __init__(
        self,
        min_speedup: float = 2.0,
        target_cycles_per_frame: int | None = None,
        mvau_wwidth_max: int = 36,
        fpgapart: str | None = None,
        regroup: bool = False,
        short_index: bool = False,
        reorder: bool = False,
        lutram_depth: int = 0,
    ) -> None:
        """Set the gain from which on a layer is switched and, optionally, the cycles per
        frame to fold the sparse layers for, the part to estimate their resources for,
        whether their rows may be regrouped, whether their weights may be stored with
        short indices, whether their inputs may be reordered and up to how many words their
        weights are held in distributed RAM."""
        super().__init__()
        self.min_speedup = min_speedup
        self.target_cycles_per_frame = target_cycles_per_frame
        self.mvau_wwidth_max = mvau_wwidth_max
        self.fpgapart = fpgapart
        self.regroup = regroup
        self.short_index = short_index
        self.reorder = reorder
        self.lutram_depth = lutram_depth

    def _place_weights(self, inst: "MVAU_rtl", ram_style: str) -> None:
        """Choose the memory of the weights of the sparse variant at its folding, whose beats
        have been counted: distributed RAM for up to ``lutram_depth`` words, otherwise and for
        a layer that asks for a certain memory what the layer has (``ram_style``)."""
        if ram_style == "auto" and inst.memstream_depth() <= self.lutram_depth:
            ram_style = "distributed"
        inst.set_nodeattr("ram_style", ram_style)

    def _reorders(self, matrix: np.ndarray, max_simd: int) -> "Callable[[int], list[list[int]]]":
        """Return for a SIMD the ways the inputs of a layer may be reordered at it, as values
        of ``sfcsr_reorder``: none unless ``reorder`` is set and the weights hold N:M along
        the lanes at a stride that some SIMD up to ``max_simd`` is a multiple of."""
        pattern = None
        if self.reorder:
            cols = matrix.shape[1]
            strides = [s for s in range(1, max_simd // 2 + 1) if cols % s == 0]
            pattern = find_lane_nm(matrix, strides)
            if pattern is not None and 2 * pattern[0] > pattern[1]:
                # more than half of a group: what unstructured sparse weights hold by chance
                pattern = None

        def reorders(simd: int) -> list[list[int]]:
            if pattern is None:
                return []
            _, words, stride = pattern
            if simd % stride or simd == stride or matrix.shape[1] % (simd * words):
                return []
            return [[stride, words]]

        return reorders

    def _set_folding(
        self,
        inst: "MVAU_rtl",
        model: ModelWrapper,
        pe: int,
        simd: int,
        reorder: list[int] | None = None,
        ram_style: str = "auto",
        window: int | None = None,
    ) -> None:
        """Give the sparse variant of a layer a folding and count its beats, with regrouped
        rows if that takes fewer beats, and with its inputs reordered as given. The memory of
        the weights follows from the beats and from the ``ram_style`` of the layer. Its
        weights are indexed within ``window``, or within the one that takes the fewest bits
        of weight memory if none is given."""
        inst.set_nodeattr("PE", pe)
        inst.set_nodeattr("SIMD", simd)
        inst.set_sfcsr_reorder(reorder or [])
        inst.set_nodeattr("sfcsr_regroup", 0)
        inst.set_nodeattr("sfcsr_short_index", int(self.short_index))
        if self.target_cycles_per_frame is not None:
            # with short indices a layer may take the cycles it is folded for
            vectors = int(np.prod(inst.get_nodeattr("numInputVectors")))
            inst.set_nodeattr("sfcsr_max_beats", self.target_cycles_per_frame // vectors)
        if window is not None:
            inst.set_nodeattr("sfcsr_short_index", 2)
            inst.set_nodeattr("sfcsr_window", window)
        inst.prepare_sfcsr(model)
        if self.regroup:
            beats = inst.get_nodeattr("sfcsr_beats")
            inst.set_nodeattr("sfcsr_regroup", 1)
            inst.prepare_sfcsr(model)
            if inst.get_nodeattr("sfcsr_beats") >= beats:
                inst.set_nodeattr("sfcsr_regroup", 0)
                inst.prepare_sfcsr(model)
        self._place_weights(inst, ram_style)

    def _sparse_folding(
        self, inst: "MVAU_rtl", dense_inst: "HWCustomOp", model: ModelWrapper
    ) -> tuple[int, int, list[int], int | None] | None:
        """Return the folding (PE, SIMD) the sparse variant of a layer gets, how its inputs
        are reordered (``sfcsr_reorder``) and the window its weights are indexed within (None:
        the one that takes the fewest bits), or None if the layer is to be kept as it is.

        Args:
            inst: The sparse variant of the layer, with the folding of the layer.
            dense_inst: The layer as it is.
            model: Model the layer belongs to.
        """
        folding = (inst.get_nodeattr("PE"), inst.get_nodeattr("SIMD"))
        weight_bits = inst.get_input_datatype(1).bitwidth()
        input_width = inst.get_nodeattr("MW")
        # one row per output: the weights are stored as (MW, MH)
        matrix = model.get_initializer(inst.onnx_node.input[1]).T
        max_simd = max(1, self.mvau_wwidth_max // weight_bits)
        reorders = self._reorders(matrix, max(max_simd, folding[1]))
        if self.target_cycles_per_frame is None:
            # the folding stays: its inputs are reordered if that takes fewer beats
            pe, simd = folding
            for reorder in reorders(simd):
                ordered = matrix[:, lane_block_order(input_width, simd, *reorder)]
                regroup = self.regroup
                if (
                    sfcsr_group_beats(ordered, pe, simd, regroup).sum()
                    < sfcsr_group_beats(matrix, pe, simd, regroup).sum()
                ):
                    return pe, simd, reorder, None
            return pe, simd, [], None
        vectors = int(np.prod(inst.get_nodeattr("numInputVectors")))
        max_cycles = self.target_cycles_per_frame // vectors
        dense_time = folding[0] * folding[1] * inst.calc_wmem()
        ram_style = cast("str", dense_inst.get_nodeattr("ram_style"))
        fpgapart = self.fpgapart

        def orders(simd: int) -> list[np.ndarray]:
            return [lane_block_order(input_width, simd, *r) for r in reorders(simd)]

        estimated_luts = None
        windows: dict[tuple[int, int, int], int] = {}  # the cheapest one for a folding and order
        if fpgapart is not None:
            dense_resources = dense_inst.node_res_estimation(fpgapart)

            def estimated_luts(pe: int, simd: int, beats: int, order: int = 0) -> float:
                """Return the resources of a folding as LUTs with the cheapest window,
                infinity if it is not to be used."""
                ordered = matrix[:, orders(simd)[order - 1]] if order else matrix
                inst.set_nodeattr("PE", pe)
                inst.set_nodeattr("SIMD", simd)
                inst.set_sfcsr_reorder(reorders(simd)[order - 1] if order else [])
                inst.set_nodeattr("sfcsr_short_index", 2 if self.short_index else 0)
                plain_beats = int(sfcsr_group_beats(ordered, pe, simd).sum())
                choices = sfcsr_windows(ordered, pe, simd, max_cycles) if self.short_index else []
                cheapest = math.inf
                for window in [0, *choices]:
                    # the rows are regrouped where that takes fewer beats, as in _set_folding:
                    # with a window it never does
                    regrouped = self.regroup and window == 0 and beats < plain_beats
                    inst.set_nodeattr("sfcsr_regroup", int(regrouped))
                    inst.set_nodeattr("sfcsr_window", window)
                    inst.set_sfcsr_beats(ordered, beats if regrouped else plain_beats)
                    slot_time = (
                        pe * simd * max(input_width // simd, inst.get_nodeattr("sfcsr_beats"))
                    )
                    if dense_time / slot_time < self.min_speedup:
                        continue
                    self._place_weights(inst, ram_style)
                    resources = inst.node_res_estimation(fpgapart)
                    luts = lut_equivalents(resources)
                    if (
                        luts <= lut_equivalents(dense_resources)
                        and resources["DSP"] <= dense_resources["DSP"]
                        and luts < cheapest
                    ):
                        cheapest = luts
                        windows[pe, simd, order] = window
                return cheapest

        if any(reorders(simd) for simd in range(1, max_simd + 1)):
            cheapest = cheapest_sfcsr_folding(
                matrix,
                max_cycles,
                max_simd=max_simd,
                cost=estimated_luts,
                regroup=self.regroup,
                orders=orders,
            )
        else:
            cheapest = cheapest_sfcsr_folding(
                matrix,
                max_cycles,
                max_simd=max_simd,
                cost=estimated_luts,
                regroup=self.regroup,
            )
        if cheapest is None:
            # without estimates, a layer that no folding brings within the cycles is
            # judged at its folding
            return None if fpgapart is not None else (*folding, [], None)
        pe, simd = cheapest[:2]
        order = cheapest[3] if len(cheapest) > 3 else 0
        window = windows.get((pe, simd, order)) if self.short_index else None
        return pe, simd, reorders(simd)[order - 1] if order else [], window

    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]:
        """Replace eligible MVAU nodes with sparse weights by the sparse variant."""
        graph = model.graph
        graph_modified = False
        for node_ind, node in enumerate(list(graph.node)):
            if node.op_type not in ("MVAU_hls", "MVAU_rtl"):
                continue
            node_inst = getCustomOp(node)
            if node.op_type == "MVAU_rtl" and node_inst.get_nodeattr("weight_format") == "sfcsr":
                # already the sparse core: count its beats again if its folding has changed
                if list(node_inst.get_nodeattr("sfcsr_folding")) != node_inst.sfcsr_counted_for():
                    try:
                        node_inst.prepare_sfcsr(model)
                    except FINNUserError as e:
                        log.warning(f"Could not count the SF-CSR beats again: {e}")
                continue
            # the sparse variant of the node, judged before it replaces the node
            new_node = helper.make_node(
                "MVAU_rtl",
                node.input,
                node.output,
                domain="finn.custom_op.fpgadataflow.rtl",
                name=node.name,
            )
            allowed = set(rtl_variants["MVAU_rtl"](new_node).get_nodeattr_types().keys())
            for attribute in node.attribute:
                if attribute.name in allowed:
                    new_node.attribute.append(attribute)
            new_inst = getCustomOp(new_node)
            new_inst.set_nodeattr("weight_format", "sfcsr")
            ram_style = new_inst.get_nodeattr("ram_style")
            try:
                # checks the constraints and counts the SF-CSR beats of the weights
                self._set_folding(
                    new_inst,
                    model,
                    new_inst.get_nodeattr("PE"),
                    new_inst.get_nodeattr("SIMD"),
                    ram_style=ram_style,
                )
                dense_slots = new_inst.get_nodeattr("PE") * new_inst.get_nodeattr("SIMD")
                dense_cycles = new_inst.calc_wmem()
                dense = (
                    f"PE={node_inst.get_nodeattr('PE')}, SIMD={node_inst.get_nodeattr('SIMD')} "
                    f"with {dense_cycles} dense steps per input vector"
                )
                folding = self._sparse_folding(new_inst, node_inst, model)
                if folding is None:
                    log.info(
                        f"{node.name}: keeping the {node.op_type} ({dense}) since no folding "
                        f"of the sparse RTL MVU both gains {self.min_speedup:g}x in multiplier "
                        f"time and stays within the estimated resources of the layer."
                    )
                    continue
                pe, simd, reorder, window = folding
                self._set_folding(new_inst, model, pe, simd, reorder, ram_style, window)
            except FINNUserError as e:
                log.info(f"Keeping the {node.op_type}: {e}")
                continue
            beats = new_inst.get_nodeattr("sfcsr_beats")
            input_words = new_inst.get_nodeattr("MW") // simd
            sparse_cycles = max(input_words, beats)
            gain = (dense_slots * dense_cycles) / (pe * simd * sparse_cycles)
            sparse = (
                f"PE={pe}, SIMD={simd} with {beats} SF-CSR beats"
                f"{' of regrouped rows' if new_inst.get_nodeattr('sfcsr_regroup') else ''} "
                f"and {input_words} input words per input vector"
                + (
                    f", indexed within windows of {new_inst.get_nodeattr('sfcsr_window')}"
                    if new_inst.get_nodeattr("sfcsr_window")
                    else ""
                )
                + (
                    ", weights in distributed RAM"
                    if new_inst.get_nodeattr("ram_style") != ram_style
                    else ""
                )
            )
            if gain < self.min_speedup:
                log.info(
                    f"{node.name}: keeping the {node.op_type} ({dense}) since the sparse RTL "
                    f"MVU ({sparse}) would only gain {gain:.2f}x in multiplier time, less "
                    f"than the required {self.min_speedup:g}x."
                )
                continue
            graph.node.insert(node_ind, new_node)
            graph.node.remove(node)
            log.info(
                f"{node.name}: using the sparse RTL MVU ({sparse}) instead of the "
                f"{node.op_type} ({dense}), a gain of {gain:.2f}x in multiplier time."
            )
            graph_modified = True
        return (model, graph_modified)
