# Copyright (C) 2026, Changhong Li
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RTL backend of FusedLayers: the fused chain as one pipelined adder graph."""

import math
import numpy as np
import shutil
from onnx import GraphProto
from pathlib import Path
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from typing import cast

from finn.custom_op.fpgadataflow.fused_layers import FusedLayers
from finn.custom_op.fpgadataflow.hwcustomop import NodeAttrTypes
from finn.custom_op.fpgadataflow.rtl import register_custom_op
from finn.custom_op.fpgadataflow.rtl.da_codegen import (
    ALKAID_LICENSE_FILES,
    ALKAID_NOTICE_FILE,
    DA_LUT_PER_COST_BIT,
    DACore,
    build_fused_core,
    build_program_core,
    program_from_string,
)
from finn.custom_op.fpgadataflow.rtlbackend import RTLBackend
from finn.util.data_packing import npy_to_rtlsim_input, rtlsim_output_to_npy
from finn.util.exception import FINNInternalError
from finn.util.settings import get_settings

# LUTs per weight bit as long as the solver has not run, as for the DA MVAU
FUSED_FALLBACK_LUT_PER_WEIGHT_BIT = 1.0


@register_custom_op
class FusedLayers_rtl(FusedLayers, RTLBackend):
    """Fused unrolled layers as one adder graph (alkaid), in the stream wrapper of the
    distributed-arithmetic MVU (``finn-rtllib/mvu_da``)."""

    def get_nodeattr_types(self) -> NodeAttrTypes:
        """Return nodeattr types."""
        my_attrs = FusedLayers.get_nodeattr_types(self)
        my_attrs.update(RTLBackend.get_nodeattr_types(self))
        return my_attrs

    def _rtllib_dir(self) -> Path:
        """Return the finn-rtllib directory of the stream wrapper."""
        return Path(get_settings().finn_rtllib) / "mvu_da"

    def build_core(self, model: ModelWrapper, clk: float, top_name: str) -> DACore:
        """Run the solver on the fused layers and record its results in the node.

        Args:
            model: ONNX model wrapper holding the parameters of the layers.
            clk: Target clock period in ns (sets the per-stage latency budget).
            top_name: Verilog top module name of this node.

        Returns:
            The generated core.
        """
        program = cast("str", self.get_nodeattr("program"))
        if program:
            core = build_program_core(
                program_from_string(program),
                self.get_input_datatype(),
                self.get_output_datatype(),
                f"{top_name}_da_core",
                cast("int", self.get_nodeattr("out_frac")),
                latency_cutoff=cast("float", self.get_nodeattr("da_latency_cutoff")),
                clk_ns=clk,
                ternary_fuse=bool(self.get_nodeattr("da_ternary_fuse")),
            )
            return self._record(core)
        core = build_fused_core(
            self.get_layers(model),
            self.get_input_datatype(),
            self.get_output_datatype(),
            self.mw,
            f"{top_name}_da_core",
            hard_dc=cast("int", self.get_nodeattr("da_hard_dc")),
            latency_cutoff=cast("float", self.get_nodeattr("da_latency_cutoff")),
            clk_ns=clk,
            ternary_fuse=bool(self.get_nodeattr("da_ternary_fuse")),
            act_mode=cast("str", self.get_nodeattr("act_mode")),
        )
        return self._record(core)

    def _record(self, core: DACore) -> DACore:
        """Check the size of a generated core and record the results of the solver."""
        if core.mh != self.mh or core.mw != self.mw:
            raise FINNInternalError(
                f"{self.onnx_node.name}: the core has {core.mw} inputs and {core.mh} outputs, "
                f"not MW={self.mw} and MH={self.mh}"
            )
        self.set_nodeattr("da_cost", core.cost)
        self.set_nodeattr("da_adders", core.adders)
        self.set_nodeattr("da_depth", core.depth)
        self.set_nodeattr("da_latency_cycles", core.latency_cycles)
        if core.act_modes:  # ONNX cannot store an empty list of strings
            self.set_nodeattr("act_modes", core.act_modes)
        return core

    def generate_hdl(self, model: ModelWrapper, fpgapart: str, clk: float) -> None:  # noqa: ARG002
        """Generate the fused core and its AXI wrapper.

        Args:
            model: ONNX model wrapper holding the parameters of the layers.
            fpgapart: Target FPGA part number (unused).
            clk: Target clock period in ns.
        """
        code_gen_dir = Path(cast("str", self.get_nodeattr("code_gen_dir_ipgen")))
        top = self.get_verilog_top_module_name()
        # save top module name so we can refer to it after this node has been renamed
        self.set_nodeattr("gen_top_module", top)
        core = self.build_core(model, clk, top)
        for fname, text in core.files.items():
            (code_gen_dir / fname).write_text(text)
        if core.notice:
            # attribution + license texts for the copied alkaid primitives (LGPL-3.0)
            (code_gen_dir / ALKAID_NOTICE_FILE).write_text(core.notice)
            for lic in ALKAID_LICENSE_FILES:
                shutil.copyfile(
                    self._rtllib_dir() / "third_party" / "alkaid" / lic, code_gen_dir / lic
                )
        # a BIPOLAR output travels as a bit
        code_gen_dict = {
            "$MODULE_NAME_AXI_WRAPPER$": top,
            "$DA_CORE_WRAPPER$": core.wrapper_name,
            "$MW$": str(self.mw),
            "$MH$": str(self.mh),
            "$ACTIVATION_WIDTH$": str(self.get_input_datatype().bitwidth()),
            "$ACCU_WIDTH$": str(self.get_output_datatype().bitwidth()),
            "$SIGNED_OUTPUT$": str(int(core.out_signed)),
            "$CORE_LATENCY$": str(core.latency_cycles),
            "$OUT_SLOT_WIDTH$": str(core.out_slot_width),
            "$OUT_SHIFT_LEFT$": str(core.out_shift_left),
        }
        template = (self._rtllib_dir() / "mvu_da_axi_wrapper.v").read_text()
        for key, val in code_gen_dict.items():
            template = template.replace(key, val)
        (code_gen_dir / f"{top}_wrapper.v").write_text(template)
        # set ipgen_path and ip_path so that HLS-Synth transformation
        # and stich_ip transformation do not complain
        self.set_nodeattr("ipgen_path", str(code_gen_dir))
        self.set_nodeattr("ip_path", str(code_gen_dir))

    def get_rtl_file_list(self, abspath: bool = False) -> list[str]:
        """Return the wrapper, the generated core and the shared stream bracket.

        Args:
            abspath: If True, return absolute paths, otherwise file names only.

        Returns:
            The Verilog files of the node, sorted for reproducible file lists.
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

    def code_generation_ipi(self) -> list[str]:
        """Return the Vivado IPI commands that add the sources and instantiate the node."""
        cmd = [f"add_files -norecurse {f}" for f in self.get_rtl_file_list(abspath=True)]
        gen_top_module = cast("str", self.get_nodeattr("gen_top_module"))
        cmd.append(f"create_bd_cell -type hier -reference {gen_top_module} {self.onnx_node.name}")
        return cmd

    def execute_node(self, context: dict[str, np.ndarray], graph: GraphProto) -> None:
        """Execute the node in Python (cppsim) or in the RTL simulation (rtlsim).

        Args:
            context: Dictionary mapping tensor names to numpy arrays.
            graph: ONNX graph containing this node.
        """
        mode = self.get_nodeattr("exec_mode")
        if mode == "cppsim":
            FusedLayers.execute_node(self, context, graph)
            return
        if mode != "rtlsim":
            raise FINNInternalError(
                f"{self.onnx_node.name}: invalid exec_mode {mode}, "
                'must be one of ("cppsim", "rtlsim")'
            )
        node = self.onnx_node
        code_gen_dir = Path(cast("str", self.get_nodeattr("code_gen_dir_ipgen")))
        export_idt = self.get_input_datatype()
        inp = context[node.input[0]].reshape(self.get_folded_input_shape())
        if export_idt == DataType["BIPOLAR"]:
            # bipolar activations travel as single bits, 0 for -1 and 1 for +1
            inp = (inp + 1) / 2
            export_idt = DataType["BINARY"]
        np.save(code_gen_dir / "input_0.npy", inp.copy())
        sim = self.get_rtlsim()
        stream = npy_to_rtlsim_input(
            str(code_gen_dir / "input_0.npy"), export_idt, self.get_instream_width()
        )
        super().reset_rtlsim(sim)
        io_dict = {"inputs": {"in0": stream}, "outputs": {"out0": []}}
        self.rtlsim_multi_io(sim, io_dict)
        super().close_rtlsim(sim)
        odt = self.get_output_datatype()
        out_npy = str(code_gen_dir / "output.npy")
        rtlsim_output_to_npy(
            io_dict["outputs"]["out0"],
            out_npy,
            odt,
            self.get_folded_output_shape(),
            self.get_outstream_width(),
            odt.bitwidth(),
        )
        output = np.load(out_npy)
        context[node.output[0]] = np.asarray(output, dtype=np.float32).reshape(
            self.get_normal_output_shape()
        )

    def lut_estimation(self, fpgapart: str) -> int:  # noqa: ARG002
        """Estimate LUTs: the calibrated cost of the adder graph and the output queue of the
        stream bracket, as for the distributed-arithmetic MVU."""
        queue_luts = self.mh * self.get_output_datatype().bitwidth()
        da_cost = cast("float", self.get_nodeattr("da_cost"))
        if da_cost > 0:
            return math.ceil(da_cost * DA_LUT_PER_COST_BIT) + queue_luts
        # coarse estimate as long as the solver has not run: the bits of the input and
        # output vectors of every layer, as a stand-in for its weights
        width = self.mw * self.get_input_datatype().bitwidth()
        return (
            math.ceil(
                FUSED_FALLBACK_LUT_PER_WEIGHT_BIT
                * width
                * len(cast("list[str]", self.get_nodeattr("layer_kinds")))
            )
            + queue_luts
        )
