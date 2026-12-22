# Copyright (C) 2024, Advanced Micro Devices, Inc.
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

"""RTL implementation of the Matrix Vector Activation Unit (MVAU).

This module provides an RTL-based implementation of the Matrix Vector Activation
Unit for FPGA acceleration, supporting features like double-pumped DSPs, tiled
compute (TH > 1), sparse weights in SF-CSR form and various weight memory modes.
"""

import math
import numpy as np
import shutil
from onnx import GraphProto, NodeProto
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.basic import get_by_name
from typing import TYPE_CHECKING, Literal, cast

from finn.custom_op.fpgadataflow.hwcustomop import NodeAttrTypes
from finn.custom_op.fpgadataflow.matrixvectoractivation import MVAU
from finn.custom_op.fpgadataflow.rtl import register_custom_op
from finn.custom_op.fpgadataflow.rtl.da_codegen import (
    ALKAID_LICENSE_FILES,
    ALKAID_NOTICE_FILE,
    DA_LUT_PER_COST_BIT,
    build_da_core,
)
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.basic import get_dsp_block, get_dsp_datapath_limits
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.exception import FINNInternalError, FINNUserError
from finn.util.memutil import RAMB18_ASPECT_RATIOS
from finn.util.settings import get_settings
from finn.util.sfcsr import (
    SFCSRWeights,
    cheapest_sfcsr_window,
    encode_sfcsr,
    lane_block_order,
    out_word_width,
    pack_sfcsr_beats,
    pack_sfcsr_out_words,
    sfcsr_group_beats,
    sfcsr_window_beats,
    sfcsr_word_width,
    sfidx_width,
)

if TYPE_CHECKING:
    from finn.custom_op.fpgadataflow.rtl.da_codegen import DACore
    from finn.transformation.fpgadataflow.loop_rolling import LoopBodyInputType

# ONNX i/o tensor shape assumptions for MatrixVectorActivation_rtl:
# input 0 is the input tensor, shape (.., i_size) = (..., MW)
# input 1 is the weight tensor, shape (i_size, o_size) = (MW, MH)
# output 0 is the output tensor, shape (.., o_size) = (..., MH)
# the ... here can be any shape (representing groups of vectors)

# finn-rtllib/mvu sources of the untiled (TH=1) MVU core
_RTL_SOURCES = [
    "mvu_pkg.sv",
    "mvu_vvu_axi.sv",
    "replay_buffer.sv",
    "mvu.sv",
    "mvu_vvu_8sx9_dsp58.sv",
    "add_multi.sv",
]
# finn-rtllib/mvu_tiled sources of the tiled (TH>1) MVU core, in the order they are
# added to the Vivado IPI project
_RTL_SOURCES_TILED_IPI = [
    "../skid/skid.sv",
    "../mvu/mvu_pkg.sv",
    "../mvu/add_multi.sv",
    "mvu_tiled_axi.sv",
    "cu_mvau_tiled.sv",
    "acc_stage.sv",
    "input_gen.sv",
    "weights_buff_tile.sv",
]
# the same tiled MVU sources, in the order they are compiled for rtlsim
_RTL_SOURCES_TILED = [
    "../skid/skid.sv",
    "../mvu/mvu_pkg.sv",
    "../mvu/add_multi.sv",
    "acc_stage.sv",
    "input_gen.sv",
    "weights_buff_tile.sv",
    "cu_mvau_tiled.sv",
    "mvu_tiled_axi.sv",
]

# finn-rtllib/mvu_sfcsr source of the sparse MVU core (weight_format=sfcsr)
_RTL_SOURCES_SFCSR = ["mvu_sfcsr_axi.sv"]
# resType to the MULT_STYLE parameter of the sparse MVU core
_SFCSR_MULT_STYLE = {"auto": 0, "lut": 1, "dsp": 2}

# LUT estimate of the sparse MVU core beyond the structure of its datapath: the control
# of the banks, the output queue and the memstream, and per multiplier with its share of the
# adder tree the pipeline and index logic. A product of up to six input bits is a LUT per result
# bit, a larger one a LUT per partial product bit and an adder. Regrouped rows have longer
# indices and more banks. Fitted to 42 units with LUT multipliers, 32 of 2 and 4 bits alone
# (xczu7ev, 5 ns) and ten of 3 bits in a placed ResNet-18 (xcu55c), which the estimate matches
# within 20 %.
SFCSR_LUT_BASE = 200
SFCSR_LUT_PER_SMALL_MULTIPLIER = 6
SFCSR_LUT_PER_MULTIPLIER = 10
SFCSR_LUT_PER_REGROUPED_MULTIPLIER = 2.5
# LUTs of the input reordering (sfcsr_reorder) per bit of a window of input words: a window
# is collected and one is put out, and every bit put out is loaded from the collected window or
# shifted on. Placed and routed alone, a window of 4 words of 36 3-bit lanes took 172 LUTs
# (and 870 FFs) on xcu55c at 5 ns.
SFCSR_LUT_PER_REORDER_BIT = 0.4

# An activation memory of the sparse MVU core goes to block RAM if it holds more bits than
# half a RAMB18, to distributed RAM otherwise (ACT_MEM_STYLE in mvu_sfcsr_axi.sv)
SFCSR_ACT_MEM_BLOCK_BITS = 9216

# Coarse LUT estimate per weight and operand bit for the distributed-arithmetic
# core before the alkaid solution (da_cost) is available; ~1 LUT per (W+A) per
# weight matches the dense 4-bit/8-bit results reported for da4ml.
DA_FALLBACK_LUT_PER_WEIGHT_BIT = 1.0


@register_custom_op
class MVAU_rtl(MVAU, RTLBackend):
    """Class that corresponds to finn-rtl Matrix Vector Unit."""

    def __init__(self, onnx_node: NodeProto, **kwargs: int) -> None:
        """Initialize the RTL Matrix Vector Activation Unit.

        Args:
            onnx_node: ONNX node to wrap.
            **kwargs: Additional arguments passed to the parent class.
        """
        super().__init__(onnx_node, **kwargs)

    def get_nodeattr_types(self) -> NodeAttrTypes:
        """Return node attribute types, adding pumpedCompute to MVAU and RTLBackend attributes."""
        my_attrs: NodeAttrTypes = {
            # Double-pumped DSPs enabled
            "pumpedCompute": ("i", False, 0, {0, 1}),
            # --- distributed-arithmetic core (mem_mode=internal_embedded) ---
            # alkaid depth constraint for the adder trees (-1: unconstrained)
            "da_hard_dc": ("i", False, 2),
            # per-stage latency budget in alkaid's surrogate units
            # (0: derive from the target clock period)
            "da_latency_cutoff": ("f", False, 0.0),
            # fuse adder pairs into three-input adders (alkaid default flow)
            "da_ternary_fuse": ("i", False, 1, {0, 1}),
            # results written by the code generator (read-only)
            "da_cost": ("f", False, 0.0),
            "da_adders": ("i", False, 0),
            "da_depth": ("f", False, 0.0),
            "da_latency_cycles": ("i", False, 0),
            # --- sparse weights (mem_mode=internal_decoupled) ---
            # dense: the weight memory holds one weight per PE x SIMD slot and step of
            #        the folded schedule
            # sfcsr: it only holds the nonzero weights, in SF-CSR form (finn.util.sfcsr),
            #        which the sparse core of finn-rtllib/mvu_sfcsr processes
            "weight_format": ("s", False, "dense", {"dense", "sfcsr"}),
            # sfcsr only: compute the rows in row groups other than their output words so
            # that rows with many nonzero weights share a row group, which takes fewer
            # beats (finn.util.sfcsr.sfcsr_row_groups); the core puts its results back
            # into order
            "sfcsr_regroup": ("i", False, 0, {0, 1}),
            # sfcsr only: store a weight with the place of its input word in a window of
            # input words instead of among all of them, if that takes fewer bits of weight
            # memory (finn.util.sfcsr.cheapest_sfcsr_window), as it does for weights that
            # are spread evenly, such as N:M sparsity along the lanes. A row group then
            # always takes the beats of its fullest slot; they may add up to the input
            # words per input vector, which bound the cycles anyway, or to sfcsr_max_beats.
            # 2: with the window that sfcsr_window asks for, 0 for indices among all input
            # words, as a search that compares the costs has chosen it
            "sfcsr_short_index": ("i", False, 0, {0, 1, 2}),
            "sfcsr_max_beats": ("i", False, 0),
            # sfcsr only: [S, M] to reorder the inputs of every M input words by blocks of S
            # lanes before the core stores them (finn.util.sfcsr.lane_block_order), with a
            # SIMD that is a multiple of S: weights pruned to N:M along the lanes at the
            # stride S with groups of M then keep all slots full at this SIMD as well. The
            # weights are stored for the inputs in that order. []: inputs in their order
            "sfcsr_reorder": ("ints", False, []),
            # SF-CSR beats per input vector, the input words per window (0 without
            # windows) and what they were counted for: the folding [PE, SIMD], followed by
            # a 1 if with regrouped rows, by a 2 and sfcsr_max_beats if with short
            # indices, or by a 4 and the window if that is given, and by a 3 and
            # sfcsr_reorder if with reordered inputs; written by prepare_sfcsr (read-only
            # but for a window that is given)
            "sfcsr_beats": ("i", False, 0),
            "sfcsr_window": ("i", False, 0),
            "sfcsr_folding": ("ints", False, []),
        }
        my_attrs.update(MVAU.get_nodeattr_types(self))
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    @property
    def pumped_compute(self) -> int:
        """Get whether the compute core runs at 2x clock (0/1)."""
        return cast("int", self.get_nodeattr("pumpedCompute"))

    def _rtllib_dir(self) -> Path:
        """Return the finn-rtllib directory of the MVU core (mvu, mvu_tiled, mvu_da, mvu_sfcsr)."""
        if self._is_sfcsr_mode():
            core = "mvu_sfcsr"
        else:
            core = "mvu_da" if self._is_da_mode() else "mvu_tiled" if self.th > 1 else "mvu"
        return Path(get_settings().finn_rtllib) / core

    # ------------------------------------------------------------------
    # Distributed-arithmetic core (mem_mode=internal_embedded)
    # ------------------------------------------------------------------
    def _is_da_mode(self) -> bool:
        """Return True if this node uses the constant-weight distributed-arithmetic core."""
        return self.mem_mode == "internal_embedded"

    def check_folding(self) -> None:
        """Check the folding; the distributed-arithmetic core needs SIMD=MW and PE=MH."""
        super().check_folding()
        if self._is_da_mode() and self.calc_wmem() != 1:
            raise self._folding_error(
                "the distributed-arithmetic MVU (mem_mode=internal_embedded) needs the weight "
                f"matrix fully unrolled: SIMD=MW={self.mw} and PE=MH={self.mh}, got "
                f"SIMD={self.simd}, PE={self.pe}"
            )

    def _check_da_constraints(self, model: ModelWrapper | None = None) -> None:
        """Raise a FINNUserError naming the first violated requirement of the
        distributed-arithmetic core (only meaningful in DA mode).

        Args:
            model: ONNX model wrapper, used to check for static weights if given.
        """
        name = self.onnx_node.name
        hint = " (MVAU_rtl with mem_mode=internal_embedded)"
        checks = [
            (
                self.calc_wmem() == 1,
                f"{name}: the distributed-arithmetic MVU{hint} needs the weight matrix "
                f"fully unrolled: SIMD=MW={self.mw} and PE=MH={self.mh}, got SIMD={self.simd}, "
                f"PE={self.pe}.",
            ),
            (
                self.no_activation == 1,
                f"{name}: the distributed-arithmetic MVU{hint} requires standalone "
                "thresholds (noActivation=1).",
            ),
            (
                self.binary_xnor_mode == 0,
                f"{name}: the distributed-arithmetic MVU{hint} does not support "
                "binaryXnorMode; use BIPOLAR datatypes instead.",
            ),
            (
                self.res_type != "dsp",
                f"{name}: the distributed-arithmetic MVU{hint} is LUT-only, set "
                "resType to 'lut' (or 'auto') or use mem_mode=internal_decoupled for DSPs.",
            ),
            (
                self.runtime_writeable_weights == 0,
                f"{name}: the distributed-arithmetic MVU{hint} bakes the weights into "
                "the logic, runtime_writeable_weights is not possible.",
            ),
            (
                self.mlo_max_iter == 0,
                f"{name}: the distributed-arithmetic MVU{hint} cannot be used inside a "
                "loop body with per-iteration weights.",
            ),
            (
                self.th == 1,
                f"{name}: the distributed-arithmetic MVU{hint} does not support tiling (TH>1).",
            ),
            (
                self.pumped_compute == 0 and self.pumped_memory == 0,
                f"{name}: the distributed-arithmetic MVU{hint} does not support clock pumping.",
            ),
            (
                model is None or model.get_initializer(self.onnx_node.input[1]) is not None,
                f"{name}: the distributed-arithmetic MVU{hint} requires static weights "
                "(initializer).",
            ),
        ]
        for ok, msg in checks:
            if not ok:
                raise FINNUserError(msg)

    def _build_da_core(self, model: ModelWrapper, clk: float, top_name: str) -> "DACore":
        """Run alkaid on the weight initializer and cache the result attributes.

        Args:
            model: ONNX model wrapper holding the weight initializer.
            clk: Target clock period in ns (sets the per-stage latency budget).
            top_name: Verilog top module name of this node.

        Returns:
            The generated core.
        """
        weights = model.get_initializer(self.onnx_node.input[1])
        core = build_da_core(
            weights,
            self.get_input_datatype(0),
            self.get_input_datatype(1),
            self.get_output_datatype(),
            f"{top_name}_da_core",
            hard_dc=cast("int", self.get_nodeattr("da_hard_dc")),
            latency_cutoff=cast("float", self.get_nodeattr("da_latency_cutoff")),
            clk_ns=clk,
            ternary_fuse=bool(self.get_nodeattr("da_ternary_fuse")),
        )
        self.set_nodeattr("da_cost", core.cost)
        self.set_nodeattr("da_adders", core.adders)
        self.set_nodeattr("da_depth", core.depth)
        self.set_nodeattr("da_latency_cycles", core.latency_cycles)
        return core

    def prepare_da_solution(self, model: ModelWrapper, clk: float | None = None) -> None:
        """Run the alkaid solver without writing HDL so that the da_* result
        attributes (used by the resource estimation) are available early. Without
        a target clock the pipeline depth is not meaningful and da_latency_cycles
        is left untouched.

        Args:
            model: ONNX model wrapper holding the weight initializer.
            clk: Target clock period in ns, or None if not known yet.
        """
        self._check_da_constraints(model)
        latency_cycles = self.get_nodeattr("da_latency_cycles")
        self._build_da_core(model, clk if clk else 5.0, self.get_verilog_top_module_name())
        if clk is None:
            self.set_nodeattr("da_latency_cycles", latency_cycles)

    def _generate_hdl_da(self, model: ModelWrapper, clk: float, code_gen_dir: str) -> None:
        """Generate the distributed-arithmetic core and its AXI wrapper.

        Args:
            model: ONNX model wrapper holding the weight initializer.
            clk: Target clock period in ns.
            code_gen_dir: Directory the Verilog files are written to.
        """
        self._check_da_constraints(model)
        top = self.get_verilog_top_module_name()
        # save top module name so we can refer to it after this node has been renamed
        self.set_nodeattr("gen_top_module", top)
        core = self._build_da_core(model, clk, top)
        for fname, text in core.files.items():
            (Path(code_gen_dir) / fname).write_text(text)
        if core.notice:
            # attribution + license texts for the copied alkaid primitives (LGPL-3.0)
            (Path(code_gen_dir) / ALKAID_NOTICE_FILE).write_text(core.notice)
            license_dir = self._rtllib_dir() / "third_party" / "alkaid"
            for lic in ALKAID_LICENSE_FILES:
                shutil.copyfile(license_dir / lic, Path(code_gen_dir) / lic)

        code_gen_dict = {
            "$MODULE_NAME_AXI_WRAPPER$": top,
            "$DA_CORE_WRAPPER$": core.wrapper_name,
            "$MW$": str(self.mw),
            "$MH$": str(self.mh),
            "$ACTIVATION_WIDTH$": str(self.get_input_datatype(0).bitwidth()),
            "$ACCU_WIDTH$": str(self.get_output_datatype().bitwidth()),
            "$SIGNED_OUTPUT$": str(int(core.out_signed)),
            "$CORE_LATENCY$": str(core.latency_cycles),
            "$OUT_SLOT_WIDTH$": str(core.out_slot_width),
            "$OUT_SHIFT_LEFT$": str(core.out_shift_left),
        }
        template_wrapper = (self._rtllib_dir() / "mvu_da_axi_wrapper.v").read_text()
        for key, val in code_gen_dict.items():
            template_wrapper = template_wrapper.replace(key, val)
        (Path(code_gen_dir) / f"{top}_wrapper.v").write_text(template_wrapper)

        # set ipgen_path and ip_path so that HLS-Synth transformation
        # and stich_ip transformation do not complain
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def _get_da_file_list(self, abspath: bool) -> list[str]:
        """Return the generated Verilog of the DA core (sorted for reproducible file lists).

        Args:
            abspath: If True, return absolute paths, otherwise file names only.

        Returns:
            Wrapper, generated core files and the shared bracket.
        """
        code_gen_dir = Path(cast("str", self.get_nodeattr("code_gen_dir_ipgen")))
        top = cast("str", self.get_nodeattr("gen_top_module"))
        generated = sorted(
            f.name
            for f in code_gen_dir.iterdir()
            if f.name.startswith(top + "_da_core") and f.suffix == ".v"
        )
        files = [f"{top}_wrapper.v", *generated]
        if abspath:
            return [str(code_gen_dir / f) for f in files] + [
                str(self._rtllib_dir() / "mvu_da_axi.sv")
            ]
        return [*files, "mvu_da_axi.sv"]

    # ------------------------------------------------------------------
    # Sparse core on SF-CSR weights (weight_format=sfcsr)
    # ------------------------------------------------------------------
    def _is_sfcsr_mode(self) -> bool:
        """Return True if this node processes its weights in SF-CSR form."""
        return self.get_nodeattr("weight_format") == "sfcsr"

    def _check_sfcsr_constraints(self, model: ModelWrapper | None = None) -> None:
        """Raise a FINNUserError naming the first violated requirement of the sparse core
        (only meaningful in SF-CSR mode).

        Args:
            model: ONNX model wrapper, used to check for static weights if given.
        """
        name = self.onnx_node.name
        hint = " (MVAU_rtl with weight_format=sfcsr)"
        idt = self.get_input_datatype(0)
        wdt = self.get_input_datatype(1)
        checks = [
            (
                self.mem_mode == "internal_decoupled",
                f"{name}: the sparse MVU{hint} reads its weights from an on-chip memory, "
                f"set mem_mode to internal_decoupled instead of {self.mem_mode}.",
            ),
            (
                self.no_activation == 1,
                f"{name}: the sparse MVU{hint} requires standalone thresholds (noActivation=1).",
            ),
            (
                self.binary_xnor_mode == 0,
                f"{name}: the sparse MVU{hint} does not support binaryXnorMode, whose "
                "weights are never zero.",
            ),
            (
                idt.is_integer(),
                f"{name}: the sparse MVU{hint} needs integer or BIPOLAR activations, "
                f"got {idt.name}.",
            ),
            (
                wdt.is_integer() and wdt != DataType["BIPOLAR"],
                f"{name}: the sparse MVU{hint} needs integer weights other than BIPOLAR, "
                f"which are never zero, got {wdt.name}.",
            ),
            (
                self.runtime_writeable_weights == 0,
                f"{name}: the weight memory of the sparse MVU{hint} holds the weights in "
                "SF-CSR form, runtime_writeable_weights is not possible.",
            ),
            (
                self.mlo_max_iter == 0,
                f"{name}: the sparse MVU{hint} cannot be used inside a loop body with "
                "per-iteration weights.",
            ),
            (
                self.th == 1,
                f"{name}: the sparse MVU{hint} does not support tiling (TH>1).",
            ),
            (
                self.pumped_compute == 0 and self.pumped_memory == 0,
                f"{name}: the sparse MVU{hint} does not support clock pumping.",
            ),
            (
                model is None or model.get_initializer(self.onnx_node.input[1]) is not None,
                f"{name}: the sparse MVU{hint} requires static weights (initializer).",
            ),
        ]
        for ok, msg in checks:
            if not ok:
                raise FINNUserError(msg)

    def _sfcsr_matrix(self, model: ModelWrapper) -> np.ndarray:
        """Return the weights as a matrix of shape (MH, MW), one row per output, with the
        columns in the order in which the core stores the inputs (``sfcsr_reorder``)."""
        matrix = cast("np.ndarray", model.get_initializer(self.onnx_node.input[1])).T
        order = self.sfcsr_input_order()
        return matrix if order is None else matrix[:, order]

    def _sfcsr_reorder(self) -> tuple[int, int] | None:
        """Return the lanes per block and the input words per window by which the inputs are
        reordered (``sfcsr_reorder``), None if they keep their order.

        Raises:
            FINNUserError: If the folding cannot reorder them so.
        """
        reorder = list(cast("list[int]", self.get_nodeattr("sfcsr_reorder")))
        if not reorder:
            return None
        if len(reorder) != 2:
            raise FINNUserError(
                f"{self.onnx_node.name}: sfcsr_reorder takes the lanes per block and the input "
                f"words per window, got {reorder}."
            )
        stride, words = reorder
        if stride < 1 or words < 1 or self.simd % stride or self.mw % (self.simd * words):
            raise FINNUserError(
                f"{self.onnx_node.name}: the inputs cannot be reordered by blocks of {stride} "
                f"lanes within windows of {words} input words at SIMD={self.simd} for "
                f"MW={self.mw}: SIMD has to be a multiple of the lanes per block and MW of "
                "SIMD times the input words per window."
            )
        return stride, words

    def set_sfcsr_reorder(self, reorder: list[int]) -> None:
        """Set ``sfcsr_reorder``, to [] as well: ONNX cannot make a new attribute of an empty
        list, which the attribute then keeps from its default."""
        if reorder or get_by_name(self.onnx_node.attribute, "sfcsr_reorder") is not None:
            self.set_nodeattr("sfcsr_reorder", list(reorder))

    def sfcsr_input_order(self) -> np.ndarray | None:
        """Return the input that every position of a reordered input vector holds (see
        :func:`finn.util.sfcsr.lane_block_order`), None if the inputs keep their order."""
        reorder = self._sfcsr_reorder()
        if reorder is None:
            return None
        return lane_block_order(self.mw, self.simd, *reorder)

    def prepare_sfcsr(self, model: ModelWrapper) -> None:
        """Count the SF-CSR beats of the weights for the current folding.

        The number of beats per input vector depends on the weights, which only the model
        holds. It is stored in the attribute ``sfcsr_beats`` so that the cycle and
        resource estimates of this node can use it. The count is tied to the folding: after
        PE or SIMD have changed, the estimates fall back to the dense schedule until this
        is called again. It has to be called again after changing the weights as well; the
        code generation does so on its own.

        Args:
            model: ONNX model wrapper holding the weight initializer.
        """
        self._check_sfcsr_constraints(model)
        self.check_folding()
        matrix = self._sfcsr_matrix(model)
        beats = sfcsr_group_beats(matrix, self.pe, self.simd, self._sfcsr_regroup()).sum()
        self.set_sfcsr_beats(matrix, int(beats))

    def set_sfcsr_beats(self, matrix: np.ndarray, beats: int) -> None:
        """Choose between indices among all input words and within windows for the current
        folding and store the beats of the choice.

        Args:
            matrix: Weights of shape (MH, MW), one row per output.
            beats: SF-CSR beats of the weights without windows, with regrouped rows if
                ``sfcsr_regroup`` is set.
        """
        window = 0
        if self.get_nodeattr("sfcsr_short_index") == 2:
            window = cast("int", self.get_nodeattr("sfcsr_window"))
            if window:
                beats = sfcsr_window_beats(matrix, self.pe, self.simd, window)
        if self.get_nodeattr("sfcsr_short_index") == 1:
            # beats up to the input words do not cost cycles
            budget = max(self.mw // self.simd, cast("int", self.get_nodeattr("sfcsr_max_beats")))
            window = cheapest_sfcsr_window(
                matrix,
                self.pe,
                self.simd,
                self._sfcsr_regroup(),
                budget,
                self.get_input_datatype(1).bitwidth(),
            )
            if window:
                beats = sfcsr_window_beats(matrix, self.pe, self.simd, window)
        self.set_nodeattr("sfcsr_beats", int(beats))
        self.set_nodeattr("sfcsr_window", int(window))
        self.set_nodeattr("sfcsr_folding", self.sfcsr_counted_for())

    def _sfcsr_regroup(self) -> bool:
        """Return whether the rows are computed in regrouped row groups."""
        return self.get_nodeattr("sfcsr_regroup") == 1

    def sfcsr_counted_for(self) -> list[int]:
        """Return what the SF-CSR beats and the window depend on besides the weights: the
        folding [PE, SIMD], followed by a 1 with regrouped rows, by a 2 and
        sfcsr_max_beats with short indices, or by a 4 and the window if that is given, and
        by a 3 and sfcsr_reorder with reordered inputs."""
        short_index = self.get_nodeattr("sfcsr_short_index") == 1
        given = self.get_nodeattr("sfcsr_short_index") == 2
        reorder = list(cast("list[int]", self.get_nodeattr("sfcsr_reorder")))
        return (
            [self.pe, self.simd]
            + ([1] if self._sfcsr_regroup() else [])
            + ([2, cast("int", self.get_nodeattr("sfcsr_max_beats"))] if short_index else [])
            + ([4, cast("int", self.get_nodeattr("sfcsr_window"))] if given else [])
            + ([3, *reorder] if reorder else [])
        )

    def _sfcsr_counted(self) -> bool:
        """Return whether prepare_sfcsr has run for the current folding and options."""
        counted_for = list(cast("list[int]", self.get_nodeattr("sfcsr_folding")))
        return counted_for == self.sfcsr_counted_for()

    def _sfcsr_window(self) -> int:
        """Return the input words per window that the weights are indexed within, 0 if they
        are indexed among all input words or prepare_sfcsr has not run for the folding."""
        if self.get_nodeattr("sfcsr_short_index") != 0 and self._sfcsr_counted():
            return cast("int", self.get_nodeattr("sfcsr_window"))
        return 0

    def _sfcsr_weights(self, model: ModelWrapper) -> SFCSRWeights:
        """Return the weights in SF-CSR form for the current folding."""
        return encode_sfcsr(
            self._sfcsr_matrix(model),
            self.pe,
            self.simd,
            self._sfcsr_regroup(),
            self._sfcsr_window(),
        )

    def _sfcsr_period(self) -> int:
        """Return the cycles per input vector: the larger of its input words and its
        SF-CSR beats."""
        return max(self.mw // self.simd, self._sfcsr_beats())

    def _sfcsr_beats(self) -> int:
        """Return the SF-CSR beats per input vector.

        As long as prepare_sfcsr has not run for the current folding, this is the number
        of steps of the dense schedule, which no weight matrix exceeds.
        """
        beats = cast("int", self.get_nodeattr("sfcsr_beats"))
        if beats > 0 and self._sfcsr_counted():
            return beats
        return self.calc_wmem()

    def get_instream_width(self, ind: int = 0) -> int:
        """Return the width of input stream ``ind`` in bits.

        In SF-CSR mode the weight stream (``ind=1``) carries one SF-CSR beat per word.
        """
        if ind == 1 and self._is_sfcsr_mode():
            weight_bits = self.get_input_datatype(1).bitwidth()
            return sfcsr_word_width(
                self.pe, self.simd, self.mw // self.simd, weight_bits, self._sfcsr_window()
            )
        return super().get_instream_width(ind)

    def memstream_depth(self) -> int:
        """Return the words of the weight memory: the SF-CSR beats in SF-CSR mode."""
        if self._is_sfcsr_mode():
            return self._sfcsr_beats()
        return super().memstream_depth()

    def _weight_memory_shape(self) -> tuple[float, int]:
        """Return the depth in words and the width in bits of the weight memory."""
        if self._is_sfcsr_mode():
            return self._sfcsr_beats(), self.get_instream_width(1)
        return super()._weight_memory_shape()

    def get_exp_cycles(self) -> int:
        """Return the expected cycles per frame.

        The sparse core receives the next input vector while it processes the current
        one, so that an input vector takes the larger of its MW/SIMD input words and its
        SF-CSR beats.
        """
        if self._is_sfcsr_mode():
            return int(self._sfcsr_period() * np.prod(self.num_input_vectors))
        return super().get_exp_cycles()

    def generate_params(
        self, model: ModelWrapper, path: str | Path, fpgapart: str | None = None
    ) -> None:
        """Write the parameter files of this node into ``path``.

        In SF-CSR mode this is ``memblock.dat``, the image of the weight memory with one
        SF-CSR beat per line.

        Args:
            model: FINN ModelWrapper containing this node.
            path: Output directory for the generated files.
            fpgapart: Target FPGA part (unused).
        """
        if not self._is_sfcsr_mode():
            super().generate_params(model, path, fpgapart)
            return
        self.prepare_sfcsr(model)
        words = pack_sfcsr_beats(self._sfcsr_weights(model), self.get_input_datatype(1).bitwidth())
        digits = math.ceil(self.get_instream_width(1) / 4)
        (Path(path) / "memblock.dat").write_text("".join(f"{word:0{digits}x}\n" for word in words))

    def _generate_hdl_sfcsr(self, model: ModelWrapper, fpgapart: str, code_gen_dir: str) -> None:
        """Generate the weight memory image, the wrapper of the sparse core and its memstream.

        Args:
            model: ONNX model wrapper holding the weight initializer.
            fpgapart: Target FPGA part number.
            code_gen_dir: Directory the files are written to.
        """
        # checks the constraints and counts the beats that size the weight memory
        self.generate_params(model, code_gen_dir)
        top = self.get_verilog_top_module_name()
        # save top module name so we can refer to it after this node has been renamed
        self.set_nodeattr("gen_top_module", top)
        idt = self.get_input_datatype(0)
        wdt = self.get_input_datatype(1)
        odt = self.get_output_datatype()
        input_words = self.mw // self.simd
        bipolar_activations = idt == DataType["BIPOLAR"]
        # the output word of every position of every row group, as a sized literal
        groups = self.mh // self.pe
        out_word_bits = groups * self.pe * out_word_width(groups)
        weights = self._sfcsr_weights(model)
        out_words = pack_sfcsr_out_words(weights)
        reorder = self._sfcsr_reorder() or (0, 1)
        code_gen_dict = {
            "$MODULE_NAME_AXI_WRAPPER$": top,
            "$MW$": str(self.mw),
            "$MH$": str(self.mh),
            "$PE$": str(self.pe),
            "$SIMD$": str(self.simd),
            "$ACTIVATION_WIDTH$": str(idt.bitwidth()),
            "$WEIGHT_WIDTH$": str(wdt.bitwidth()),
            "$ACCU_WIDTH$": str(odt.bitwidth()),
            # bipolar activations travel as single bits, 0 for -1 and 1 for +1
            "$SIGNED_ACTIVATIONS$": str(int(idt.signed() and not bipolar_activations)),
            "$BIPOLAR_ACTIVATIONS$": str(int(bipolar_activations)),
            "$SIGNED_WEIGHTS$": str(int(wdt.signed())),
            "$SIGNED_OUTPUT$": str(int(odt.signed())),
            "$MULT_STYLE$": str(_SFCSR_MULT_STYLE[self.res_type]),
            "$SFIDX_WIDTH$": str(sfidx_width(weights.window or input_words)),
            "$REGROUP$": str(int(self._sfcsr_regroup())),
            "$PERIOD$": str(self._sfcsr_period()),
            "$WINDOW$": str(weights.window),
            "$WINDOW_BEATS$": str(max(1, weights.window_beats)),
            "$OUT_WORD$": f"{out_word_bits}'h{out_words:x}",
            # lanes per block and input words per window of the input reordering, 0: none
            "$REORDER_STRIDE$": str(reorder[0]),
            "$REORDER_WORDS$": str(reorder[1]),
        }
        template_wrapper = (self._rtllib_dir() / "mvu_sfcsr_axi_wrapper.v").read_text()
        for key, val in code_gen_dict.items():
            template_wrapper = template_wrapper.replace(key, val)
        (Path(code_gen_dir) / f"{top}_wrapper.v").write_text(template_wrapper)

        # the memstream of the weight memory, sized by memstream_depth and the stream width
        self.generate_infra_hdl(fpgapart)

        # set ipgen_path and ip_path so that HLS-Synth transformation
        # and stich_ip transformation do not complain
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def _get_sfcsr_file_list(self, abspath: bool) -> list[str]:
        """Return the wrapper and the source of the sparse core.

        Args:
            abspath: If True, return absolute paths, otherwise file names only.
        """
        top = cast("str", self.get_nodeattr("gen_top_module"))
        if abspath:
            code_gen_dir = Path(cast("str", self.get_nodeattr("code_gen_dir_ipgen")))
            return [str(code_gen_dir / f"{top}_wrapper.v")] + [
                str(self._rtllib_dir() / f) for f in _RTL_SOURCES_SFCSR
            ]
        return [f"{top}_wrapper.v", *_RTL_SOURCES_SFCSR]

    def _sfcsr_activation_memory(self) -> tuple[int, int, bool]:
        """Return the depth and the width of the activation memory that a slot of the sparse
        core reads, and whether it is a block RAM.

        The memory holds both banks of the input words of a lane, each bank with as many
        entries as the index of an input word can address. With windows an input word is
        addressed by its window and its place in it (ADDR_WIDTH in ``mvu_sfcsr_axi.sv``).
        """
        input_words = self.mw // self.simd
        window = self._sfcsr_window() or input_words
        window_bits = (input_words // window - 1).bit_length()
        depth = 2 ** (1 + window_bits + sfidx_width(window))
        width = self.get_input_datatype(0).bitwidth()
        return depth, width, depth * width > SFCSR_ACT_MEM_BLOCK_BITS

    def _sfcsr_output_memory(self) -> tuple[int, int, bool]:
        """Return the depth and the width of the memory that a position of the sparse core
        collects its results in when the rows are regrouped, and whether it is a block RAM.

        The memory has a bank for every input vector that can be between its last weight
        beat and its last output word (OUT_BANKS in ``mvu_sfcsr_axi.sv``), for which the
        core is told the cycles per input vector.
        """
        groups = self.mh // self.pe
        core_latency = 3 + (self.simd - 1).bit_length()
        banks = 1 + math.ceil((core_latency + groups + 2) / self._sfcsr_period())
        depth = 2 ** ((banks - 1).bit_length() + out_word_width(groups))
        width = self.get_output_datatype().bitwidth()
        return depth, width, depth * width > SFCSR_ACT_MEM_BLOCK_BITS

    def bram_estimation(self, fpgapart: str) -> int:
        """Estimate the RAMB18s of the weight memory and, for the sparse core, those of its
        activation and output memories in block RAM."""
        brams = super().bram_estimation(fpgapart)
        if self._is_sfcsr_mode():
            # a block RAM per slot and per position, in the widest SDP aspect ratio of its
            # depth (UG573 Table 1-10)
            memories = [(self.pe * self.simd, *self._sfcsr_activation_memory())]
            if self._sfcsr_regroup():
                memories.append((self.pe, *self._sfcsr_output_memory()))
            for count, depth, width, block in memories:
                if block:
                    ratio = next((w for d, w in RAMB18_ASPECT_RATIOS if depth <= d), None)
                    each = math.ceil(width / ratio) if ratio else width * math.ceil(depth / 16384)
                    brams += count * each
        return brams

    def _lut_estimation_sfcsr(self, fpgapart: str) -> int:
        """Estimate the LUTs of the sparse core from its structure.

        The terms follow the datapath of ``mvu_sfcsr_axi.sv``, with a base and a share per
        LUT multiplier fitted to out-of-context synthesis results (``SFCSR_LUT_BASE`` and
        ``SFCSR_LUT_PER_MULTIPLIER``). With DSP multipliers synthesis also moves adders into
        the DSPs: the single measurement of that style is 1.3 times below the estimate.
        """
        p = self.pe
        q = self.simd
        w = self.get_input_datatype(1).bitwidth()
        a = self.get_input_datatype(0).bitwidth()
        acc = self.get_output_datatype().bitwidth()
        # activation memories in distributed RAM: per slot and activation bit a LUT for up
        # to 64 entries and two per 64 entries beyond (synthesis results of the core)
        depth, _, block = self._sfcsr_activation_memory()
        activation_luts = 0 if block else p * q * a * (1 if depth <= 64 else 2 * depth // 64)
        # multipliers and adder tree, unless the multipliers are mapped to DSPs
        if self.res_type == "dsp":
            mult_luts = p * (q - 1) * (w + a + 2)
        elif w + a <= 6:
            mult_luts = p * q * (w + a + SFCSR_LUT_PER_SMALL_MULTIPLIER) + p * (w + a + 2)
        else:
            mult_luts = p * q * (w * a + w + a + SFCSR_LUT_PER_MULTIPLIER) + p * (w + a + 2)
        # accumulator and SRL output queue
        acc_luts = 2 * p * acc
        if self._sfcsr_regroup():
            mult_luts += p * q * SFCSR_LUT_PER_REGROUPED_MULTIPLIER
            # accumulator, and instead of the queue a memory per position with the table
            # of its output words: in distributed RAM about 8 LUTs per 7 bits up to 64
            # entries and two LUTs per bit and 64 entries beyond
            depth, _, block = self._sfcsr_output_memory()
            groups = self.mh // p
            memory_luts = 0 if block else acc * 8 / 7 if depth <= 64 else acc * 2 * depth // 64
            table_luts = out_word_width(groups) * math.ceil(groups / 64)
            acc_luts = p * acc + p * math.ceil(memory_luts + table_luts)
        weight_luts = 0
        if self._weights_in_lutram(fpgapart):
            weight_luts = self.get_instream_width(1) * math.ceil(self._sfcsr_beats() / 64)
        reorder = self._sfcsr_reorder()
        reorder_luts = 0 if reorder is None else reorder[1] * q * a * SFCSR_LUT_PER_REORDER_BIT
        return int(
            SFCSR_LUT_BASE + activation_luts + mult_luts + acc_luts + weight_luts + reorder_luts
        )

    def adapt_for_loop_body(self, input_types: "list[LoopBodyInputType]") -> None:  # noqa: ARG002
        """Adapt MVAU_rtl for loop body execution.

        A per-iteration indexed weight must be streamed from external memory over
        the AXI-MM interface, which only mem_mode "external_mem" instantiates
        (along with the per-iteration index input). LoopRolling flags such nodes
        by setting mlo_max_iter on the consumer of each indexed (PARAMETER) loop
        input, so gate the switch on that per-node signal rather than the
        positional loop signature. Dynamic matmuls (streamed activation weights,
        e.g. a merged branch) are not indexed per iteration, do not receive
        mlo_max_iter, and thus correctly keep their mem_mode ("dynamic").

        Args:
            input_types: Types of the loop body inputs (unused).
        """
        if self.mlo_max_iter > 0:
            self.set_nodeattr("mem_mode", "external_mem")

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        """Execute the node via Python (cppsim) or rtlsim, packing inputs and weights per mem_mode.

        Args:
            context: Dictionary mapping tensor names to numpy arrays.
            graph: ONNX graph containing this node.
        """
        mode = self.get_nodeattr("exec_mode")
        mem_mode = self.mem_mode
        node = self.onnx_node

        if mode == "cppsim":
            MVAU.execute_node(self, context, graph)
        elif mode == "rtlsim":
            code_gen_dir = cast("str", self.get_nodeattr("code_gen_dir_ipgen"))
            export_idt = self.get_input_datatype(0)
            # create a npy file fore each input of the node (in_ind is input index)
            for in_ind, inputs in enumerate(node.input):
                # it is assumed that the first input of the node is the data input
                # the second input are the weights
                if str(context[inputs].dtype) != "float32":
                    raise FINNInternalError(
                        f"{self.onnx_node.name}: input datatype is not float32 as expected"
                    )

                if in_ind == 0:
                    expected_inp_shape = self.get_folded_input_shape(in_ind)
                    reshaped_input = context[inputs].reshape(expected_inp_shape)
                    export_idt = self.get_input_datatype(in_ind)
                    if export_idt == DataType["BIPOLAR"]:
                        # bipolar activations travel as single bits, 0 for -1 and 1 for +1
                        reshaped_input = (reshaped_input + 1) / 2
                        export_idt = DataType["BINARY"]
                    # make copy before saving the array
                    reshaped_input = reshaped_input.copy()
                    np.save(str(Path(code_gen_dir) / "input_0.npy"), reshaped_input)

                if in_ind == 1 and (
                    mem_mode in ["dynamic", "external"] or self.get_nodeattr("bodies")
                ):
                    reshaped_input = context[inputs].reshape(-1, context[inputs].shape[-1])
                    self.make_weight_file(
                        reshaped_input, "decoupled_npy", f"{code_gen_dir}/input_1.npy"
                    )

            sim = self.get_rtlsim()
            nbits = self.get_instream_width()
            inp = npy_to_rtlsim_input(f"{code_gen_dir}/input_0.npy", export_idt, nbits)
            super().reset_rtlsim(sim)
            if self._is_sfcsr_mode():
                # the weight memory image, replayed for every input vector like its memstream
                image = (Path(code_gen_dir) / "memblock.dat").read_text().split()
                wei = [int(word, 16) for word in image]
                io_dict = {
                    "inputs": {"in0": inp, "in1": wei * int(np.prod(self.num_input_vectors))},
                    "outputs": {"out0": []},
                }
            elif mem_mode in [
                "external",
                "dynamic",
                "internal_decoupled",
                "external_mem",
            ] or self.get_nodeattr("bodies"):
                wnbits = self.get_instream_width(1)
                if mem_mode == "dynamic":
                    wnbits = wnbits * self.simd
                export_wdt = self.get_input_datatype(1)

                wei = npy_to_rtlsim_input(f"{code_gen_dir}/input_1.npy", export_wdt, wnbits)
                num_w_reps = np.prod(self.num_input_vectors) // self.th
                io_dict = {
                    "inputs": {"in0": inp, "in1": wei * num_w_reps},
                    "outputs": {"out0": []},
                }
            else:
                io_dict = {
                    "inputs": {"in0": inp},
                    "outputs": {"out0": []},
                }
            self.rtlsim_multi_io(sim, io_dict)
            super().close_rtlsim(sim)
            output = io_dict["outputs"]["out0"]
            odt = self.get_output_datatype()
            target_bits = odt.bitwidth()
            packed_bits = self.get_outstream_width()
            out_npy_path = f"{code_gen_dir}/output.npy"
            out_shape = self.get_folded_output_shape()
            rtlsim_output_to_npy(output, out_npy_path, odt, out_shape, packed_bits, target_bits)

            # load and reshape output
            output = np.load(out_npy_path)
            oshape = self.get_normal_output_shape()
            context[node.output[0]] = np.asarray([output], dtype=np.float32).reshape(*oshape)
        else:
            raise FINNInternalError(
                f"{self.onnx_node.name}: invalid exec_mode {mode}, "
                f'must be one of ("cppsim", "rtlsim")'
            )

    def lut_estimation(self, fpgapart: str) -> int:
        """Estimate LUT resource usage.

        Follows the same decomposition as the HLS MVAU's model, from FINN-R
        (Blott et al., 2018), restricted to the parts an RTL MVU actually builds
        out of LUTs:

        * **weight memory** -- with `internal_decoupled` + `distributed`, with
          `auto` for a shallow memory, or in a small `internal_embedded` array,
          the weights live in LUTRAM. This term
          dominates everything else and is the reason returning 0 here was so
          costly: a layer holding a 4608x512 weight matrix in distributed RAM
          measures over 100k LUTs, and anything sized from the estimates (SLR
          assignment, resource checks) was told it was free.
        * **adder tree and accumulator** -- scale with SIMD and the accumulator
          width.

        There is no multiplier term: `get_dsp_version` rejects `res_type == "lut"`,
        so an RTL MVU always multiplies in DSPs. There is no threshold term
        either, for the same reason the HLS one is conditional -- an RTL MVU has
        no integrated activation, so thresholds are separate Thresholding nodes.

        Validated against post-synthesis measurements of resnet18-w3a3 on U55C,
        where this returns 0.85-0.9 of the measured size for the three largest
        MVAUs.

        Returns
        -------
        int
            Estimated number of LUTs needed
        """
        if self._is_sfcsr_mode():
            return self._lut_estimation_sfcsr(fpgapart)
        if self._is_da_mode():
            # the flow-control bracket keeps an SRL output queue of one LUT per output bit
            queue_luts = self.mh * self.get_output_datatype().bitwidth()
            da_cost = cast("float", self.get_nodeattr("da_cost"))
            if da_cost > 0:
                # calibrated alkaid cost (active adder result bits) of the solved graph
                return math.ceil(da_cost * DA_LUT_PER_COST_BIT) + queue_luts
            # coarse per-weight estimate as long as the solver has not run for this node
            w_bits = self.get_input_datatype(1).bitwidth()
            a_bits = self.get_input_datatype(0).bitwidth()
            weights = self.mw * self.mh
            return (
                math.ceil(DA_FALLBACK_LUT_PER_WEIGHT_BIT * weights * (w_bits + a_bits)) + queue_luts
            )

        p = self.get_nodeattr("PE")
        q = self.get_nodeattr("SIMD")
        w = self.get_input_datatype(1).bitwidth()
        idt = self.get_input_datatype(0)
        a = idt.bitwidth()

        # Empirical constants, as in the HLS model.
        c0 = 300
        c1 = 1.1

        # Weights held in LUTRAM rather than block RAM.
        weight_luts = 0
        if self._weights_in_lutram(fpgapart) or (
            self.mem_mode == "internal_embedded" and self.calc_wmem() <= 128
        ):
            weight_luts = (p * q * w) * math.ceil(self.calc_wmem() / 64)

        addertree_luts = (w + a) * (2 * q - 1)

        # Same accumulator-width bound as the HLS model: fall back to the width
        # implied by the data types when accDataType is left at its INT32 default,
        # which would otherwise overestimate badly.
        acc_datatype = self.get_accumulator_datatype()
        alpha = math.log(self.get_nodeattr("MW"), 2) + w + a - 1 - int(idt.signed())
        acc_luts = min(
            acc_datatype.bitwidth(),
            np.ceil(alpha + math.log(1 + pow(2, -alpha), 2) + 1),
        )

        return int(c0 + c1 * (p * (addertree_luts + acc_luts)) + weight_luts)

    def dsp_estimation(self, fpgapart: str) -> int:
        """Estimate the number of DSPs used for the multiplications based on the DSP block type.

        Args:
            fpgapart: Target FPGA part number.

        Returns:
            Estimated number of DSP blocks.
        """
        if self._is_da_mode():
            return 0
        if self._is_sfcsr_mode():
            # one multiplier per slot, in DSPs only on request
            return self.pe * self.simd if self.res_type == "dsp" else 0
        # multiplication
        p = self.pe
        q = self.simd
        dsp_block = get_dsp_block(fpgapart)
        mult_dsp = p * np.ceil(q / 3) if dsp_block == "DSP58" else np.ceil(p / 4) * q
        return int(mult_dsp)

    def instantiate_ip(self, cmd: list[str]) -> None:
        """Append Vivado IPI commands that add the RTL sources and instantiate the MVU core.

        Args:
            cmd: List of TCL commands to which the instantiation commands are appended.
        """
        # instantiate the RTL IP
        node_name = self.onnx_node.name
        code_gen_dir = cast("str", self.get_nodeattr("code_gen_dir_ipgen"))
        gen_top_module = cast("str", self.get_nodeattr("gen_top_module"))
        if self._is_da_mode():
            # flat module reference, no weight infrastructure and no 2x clock
            for f in self._get_da_file_list(abspath=True):
                cmd.append(f"add_files -norecurse {f}")
            cmd.append(f"create_bd_cell -type hier -reference {gen_top_module} {node_name}")
            return
        if self._is_sfcsr_mode():
            # the core next to its memstream inside the hierarchy of the node, no 2x clock
            for f in self._get_sfcsr_file_list(abspath=True):
                cmd.append(f"add_files -norecurse {f}")
            cmd.append(
                f"create_bd_cell -type hier -reference {gen_top_module} /{node_name}/{node_name}"
            )
            return
        rtllib_dir = f"{self._rtllib_dir()}/"
        core_sources = _RTL_SOURCES_TILED_IPI if self.th > 1 else _RTL_SOURCES
        sourcefiles = [str(Path(code_gen_dir) / f"{gen_top_module}_wrapper.v")] + [
            rtllib_dir + f for f in core_sources
        ]

        for f in sourcefiles:
            cmd.append(f"add_files -norecurse {f}")
        if self.mem_mode in ["internal_decoupled", "dynamic", "external_mem"] or self.mlo_max_iter:
            cmd.append(
                f"create_bd_cell -type hier -reference {gen_top_module} /{node_name}/{node_name}"
            )
            # if using 2x pumped compute, connect the MVU's 2x clk input
            # to the 2x clock port. Otherwise connect 2x clk to regular clk port
            clk_name = self.get_verilog_top_module_intf_names()["clk"][0]
            if self.pumped_compute or self.pumped_memory:
                clk2x_name = self.get_verilog_top_module_intf_names()["clk2x"][0]
                cmd.append(
                    f"connect_bd_net [get_bd_pins {node_name}/{clk2x_name}] "
                    f"[get_bd_pins {node_name}/{node_name}/{clk2x_name}]"
                )
            else:
                cmd.append(
                    f"connect_bd_net [get_bd_pins {node_name}/{clk_name}] "
                    f"[get_bd_pins {node_name}/{node_name}/ap_clk2x]"
                )
        # external
        else:
            cmd.append(f"create_bd_cell -type hier -reference {gen_top_module} {node_name}")
            # For 2x pumped compute the MVU's 2x clk input is driven by the external
            # 2x clock port, which CreateStitchedIP exposes and connects for this
            # (flat) cell - nothing to connect here. Otherwise drive the unused 2x
            # clk input from the regular clock.
            clk_name = self.get_verilog_top_module_intf_names()["clk"][0]
            if not self.pumped_compute:
                cmd.append(
                    f"connect_bd_net [get_bd_pins {node_name}/{clk_name}] "
                    f"[get_bd_pins {node_name}/ap_clk2x]"
                )

    def _resolve_segment_len(self, clk: float) -> float:
        """Return the DSP chain segment length that meets the target clock period.

        Args:
            clk: Target clock period in nanoseconds.

        Returns:
            Maximum DSP chain length for the target frequency.
        """
        # Insert pipeline registers in the DSP58 chain to meet target clock frequency
        # ~0.741 ns seems the worst-case delay through first DSP
        # ~0.605 ns seems to be (on average) delay for all subsequent DSPs
        # clk >= (critical_path_dsps - 1) * 0.605 + 0.741
        if self.pumped_compute:
            ref_clk = clk / 2
            simd_factor = 6
        else:
            ref_clk = clk
            simd_factor = 3

        if ref_clk <= 0.741:
            raise FINNUserError(
                f"{self.onnx_node.name}: infeasible clk target of {ref_clk} ns, "
                f"consider lowering the targeted clock frequency."
            )
        critical_path_dsps = np.floor((ref_clk - 0.741) / 0.605 + 1)
        max_chain_len = np.ceil(self.simd / simd_factor)
        dsp_chain_len = critical_path_dsps if critical_path_dsps < max_chain_len else max_chain_len
        return float(dsp_chain_len)

    def _resolve_dsp_version(self, dsp_block: str) -> Literal[3, 2, 1]:
        """Return the RTL compute core version for the given DSP block type.

        Args:
            dsp_block: DSP block type (e.g. 'DSP58', 'DSP48E2').

        Returns:
            DSP version number (1, 2, or 3).
        """
        # Based on target device and activation/weight-width, choose the
        # supported RTL compute core
        if self.res_type == "lut":
            raise FINNUserError(
                f"{self.onnx_node.name}: the LUT-based RTL MVU is only available as the "
                "distributed-arithmetic core with mem_mode=internal_embedded, which "
                "requires SIMD=MW and PE=MH. Otherwise change resType to 'dsp' or "
                "switch to the HLS MVAU."
            )

        match dsp_block:
            case "DSP58":
                return 3
            case "DSP48E2":
                return 2
            case _:
                return 1

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:
        """Generate parameters, render the MVU wrapper template and set the codegen attributes.

        Args:
            model: ONNX model wrapper.
            fpgapart: Target FPGA part number.
            clk: Target clock period in ns.
        """
        code_gen_dir = cast("str", self.get_nodeattr("code_gen_dir_ipgen"))
        if self._is_da_mode():
            # constant weights become the adder graph, no parameter files needed
            self._generate_hdl_da(model, clk, code_gen_dir)
            return
        if self._is_sfcsr_mode():
            self._generate_hdl_sfcsr(model, fpgapart, code_gen_dir)
            return

        # Generate params as part of IP preparation
        if not self.mlo_max_iter:
            self.generate_params(model, code_gen_dir)

        template_path, code_gen_dict = self.prepare_codegen_default(fpgapart, clk)
        # determine if weights are narrow range and add parameter to code gen dict
        weights = model.get_initializer(self.onnx_node.input[1])
        wdt = self.get_input_datatype(1)
        # Weights are only a constant initializer for the non-streamed cases; dynamic-weight
        # and external-memory (MLO) layers load them at runtime instead, so there is nothing
        # to inspect here for those (check the mem_mode before touching the weights).
        narrow_weights = (
            0
            if self.mem_mode in ["dynamic", "external_mem"]
            or not isinstance(weights, np.ndarray)
            or np.min(weights) == wdt.min()
            else 1
        )
        code_gen_dict["$NARROW_WEIGHTS$"] = [str(narrow_weights)]
        # add general parameters to dictionary
        code_gen_dict["$MODULE_NAME_AXI_WRAPPER$"] = [self.get_verilog_top_module_name()]
        # save top module name so we can refer to it after this node has been renamed
        # (e.g. by GiveUniqueNodeNames(prefix) during MakeZynqProject)
        self.set_nodeattr("gen_top_module", self.get_verilog_top_module_name())

        # apply code generation to template
        template_wrapper = Path(template_path).read_text()
        for key, value in code_gen_dict.items():
            # transform list into long string separated by '\n'
            code_gen_line = "\n".join(value)
            template_wrapper = template_wrapper.replace(key, code_gen_line)
        gen_top_module = cast("str", self.get_nodeattr("gen_top_module"))
        (Path(code_gen_dir) / f"{gen_top_module}_wrapper.v").write_text(template_wrapper)

        # generate the weight-infrastructure HDL (shared MVAU helper)
        self.generate_infra_hdl(fpgapart)

        # set ipgen_path and ip_path so that HLS-Synth transformation
        # and stich_ip transformation do not complain
        self.set_nodeattr("ipgen_path", code_gen_dir)
        self.set_nodeattr("ip_path", code_gen_dir)

    def _check_tiling_constraints(self) -> None:
        """Validate the tiled-MVU (TH>1) constraints, raise if they are violated."""
        theight = self.th
        tile = self.pe * self.simd
        if tile % theight != 0:
            raise FINNUserError(
                f"{self.onnx_node.name}: TH={theight} does not divide the tile "
                f"PE*SIMD={tile}. The tiled MVU requires (PE*SIMD) % TH == 0."
            )

        # The tiled wrapper conservatively caps both activation and weight widths at 8 bits.
        act_width = self.get_input_datatype(0).bitwidth()
        if act_width > 8:
            raise FINNUserError(
                f"{self.onnx_node.name}: activation width of {act_width} bits exceeds the "
                f"tiled MVU maximum of 8 bits."
            )
        weight_width = self.get_input_datatype(1).bitwidth()
        if weight_width > 8:
            raise FINNUserError(
                f"{self.onnx_node.name}: weight width of {weight_width} bits exceeds the "
                f"tiled MVU maximum of 8 bits."
            )

        # The tile size must divide the number of input vectors evenly; otherwise the
        # final partial tile can cause output to be dropped and eventually stall.
        num_inp_vec = int(np.prod(self.num_input_vectors))
        if num_inp_vec % theight != 0:
            valid_th = [t for t in range(1, num_inp_vec + 1) if num_inp_vec % t == 0]
            raise FINNUserError(
                f"{self.onnx_node.name}: TH={theight} does not divide "
                f"numInputVectors={num_inp_vec}. The tiled MVU requires TH | numInputVectors; "
                f"choose a divisor (valid: {valid_th})."
            )

    def _check_dsp_datapath_limits(self, dsp_block: str) -> None:
        """Raise if the operand or accumulator widths exceed the target DSP datapath.

        Args:
            dsp_block: DSP block type of the target device.
        """
        # the operand and accumulator widths must fit the target DSP datapath
        # (activation->B, weight->A, accumulator->P); wider values would be
        # silently truncated or fail synthesis on the DSP-based RTL MVU
        max_act, max_weight, max_acc = get_dsp_datapath_limits(dsp_block)
        idt = self.get_input_datatype(0)
        signed_act = 1 if idt.signed() else 0
        act_width = idt.bitwidth()
        weight_width = self.get_input_datatype(1).bitwidth()
        acc_width = self.get_output_datatype().bitwidth()
        # activations sit in the signed B datapath; unsigned activations cost one
        # extra bit, so the effective width must stay below the B datapath width
        if act_width - signed_act >= max_act:
            signedness = "signed" if signed_act else "unsigned"
            raise FINNUserError(
                f"{self.onnx_node.name}: {signedness} activation width of {act_width} bits "
                f"exceeds the {dsp_block} activation datapath limit of "
                f"{max_act - 1 + signed_act} bits. Use the HLS MVAU for wider activations."
            )
        if weight_width > max_weight:
            raise FINNUserError(
                f"{self.onnx_node.name}: weight width of {weight_width} bits exceeds the "
                f"{dsp_block} weight datapath limit of {max_weight} bits. "
                f"Use the HLS MVAU for wider weights."
            )
        if acc_width > max_acc:
            raise FINNUserError(
                f"{self.onnx_node.name}: accumulator width of {acc_width} bits exceeds the "
                f"{dsp_block} accumulator datapath limit of {max_acc} bits. "
                f"Use the HLS MVAU for wider accumulators."
            )

    def prepare_codegen_default(
        self, fpgapart: str, clk: float
    ) -> tuple[str, dict[str, list[str]]]:
        """Return the wrapper template path and the code generation dictionary for this node.

        Args:
            fpgapart: Target FPGA part number.
            clk: Target clock period in ns.

        Returns:
            Template file path and code generation dictionary.
        """
        if self._is_da_mode():
            raise FINNInternalError(
                f"{self.onnx_node.name}: prepare_codegen_default is for the DSP-based "
                "RTL MVU; the distributed-arithmetic core is generated by generate_hdl."
            )
        if self._is_sfcsr_mode():
            raise FINNInternalError(
                f"{self.onnx_node.name}: prepare_codegen_default is for the DSP-based "
                "RTL MVU; the sparse core is generated by generate_hdl."
            )
        if self.th > 1:
            template_path = str(self._rtllib_dir() / "mvu_tiled_axi_wrapper.v")
        else:
            template_path = str(self._rtllib_dir() / "mvu_vvu_axi_wrapper.v")

        # check if settings are valid
        if self.pumped_compute and self.simd == 1:
            raise FINNUserError(
                f"{self.onnx_node.name}: clock pumping an input of SIMD=1 is not meaningful. "
                f"Please increase SIMD."
            )

        if self.th > 1:
            self._check_tiling_constraints()

        dsp_block = get_dsp_block(fpgapart)
        self._check_dsp_datapath_limits(dsp_block)

        signed_acts = "1" if (self.get_input_datatype(0).min() < 0) else "0"
        code_gen_dict: dict[str, list[str]] = {
            "$IS_MVU$": [str(1)],
            "$VERSION$": [str(self._resolve_dsp_version(dsp_block))],
            "$PUMPED_COMPUTE$": [str(self.pumped_compute)],
            "$MW$": [str(self.mw)],
            "$MH$": [str(self.mh)],
            "$PE$": [str(self.pe)],
            "$SIMD$": [str(self.simd)],
            "$TH$": [str(self.th)],
            "$ACTIVATION_WIDTH$": [str(self.get_input_datatype(0).bitwidth())],
            "$WEIGHT_WIDTH$": [str(self.get_input_datatype(1).bitwidth())],
            "$ACCU_WIDTH$": [str(self.get_output_datatype().bitwidth())],
            "$SIGNED_ACTIVATIONS$": [signed_acts],
            "$SEGMENTLEN$": [str(self._resolve_segment_len(clk))],
        }

        return template_path, code_gen_dict

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        """Return the list of RTL files (wrapper and MVU core sources) for this node.

        Args:
            abspath: If True, return absolute file paths; otherwise return file names
                relative to the code generation / finn-rtllib directories.

        Returns:
            List of RTL file paths.
        """
        if self._is_da_mode():
            return self._get_da_file_list(abspath)
        if self._is_sfcsr_mode():
            return self._get_sfcsr_file_list(abspath)
        if abspath:
            code_gen_dir = cast("str", self.get_nodeattr("code_gen_dir_ipgen")) + "/"
            rtllib_dir = f"{self._rtllib_dir()}/"
        else:
            code_gen_dir = ""
            rtllib_dir = ""

        core_sources = _RTL_SOURCES_TILED if self.th > 1 else _RTL_SOURCES
        gen_top_module = cast("str", self.get_nodeattr("gen_top_module"))
        return [f"{code_gen_dir}{gen_top_module}_wrapper.v"] + [
            rtllib_dir + f for f in core_sources
        ]

    def get_verilog_paths(self) -> list[str]:
        """Return the Verilog include paths, adding the mvu or mvu_tiled rtllib directory."""
        verilog_paths = super().get_verilog_paths()
        verilog_paths.append(str(self._rtllib_dir()))
        return verilog_paths
