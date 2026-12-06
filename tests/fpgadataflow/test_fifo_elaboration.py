# Copyright (C) 2026, Changhong Li
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Elaborates finn-rtllib/fifo/hdl/fifo.sv with Vivado for one depth per storage
# implementation that the RAM_STYLE "auto" selection picks. The URAM path (depth above
# 2028) instantiates the module recursively for its output queue, which Vivado failed to
# elaborate (Synth 8-521) as long as the parameters had no defaults. Simulators accepted it,
# so only out-of-context synthesis of a design with a deep FIFO showed the error.

import pytest

import os
from pathlib import Path

from finn.util.basic import launch_process_helper, make_build_dir
from finn.util.settings import get_settings

ELAB_TCL = """
read_verilog -sv {src}
synth_design -rtl -top fifo -part xcu55c-fsvh2892-2L-e -mode out_of_context \\
    -generic DEPTH={depth} -generic DATA_WIDTH={width}
puts "FIFO_ELABORATED"
"""


@pytest.mark.vivado
@pytest.mark.fpgadataflow
@pytest.mark.parametrize(
    "depth, width",
    [
        (17, 8),  # shift
        (100, 16),  # distributed
        (1024, 8),  # block
        (2048, 8),  # ultra: the smallest depth that BRAM rounding in FIFO sizing produces
        (36864, 8),  # ultra with a narrower high memory space
    ],
)
def test_fifo_elaborates(depth: int, width: int) -> None:
    src = Path(get_settings().finn_rtllib) / "fifo" / "hdl" / "fifo.sv"
    build_dir = Path(make_build_dir(f"fifo_elab_{depth}x{width}_"))
    tcl = build_dir / "elab.tcl"
    tcl.write_text(ELAB_TCL.format(src=src, depth=depth, width=width))
    out, _ = launch_process_helper(
        ["vivado", "-mode", "batch", "-nojournal", "-nolog", "-source", str(tcl)],
        cwd=build_dir,
        proc_env=os.environ.copy(),
        print_stdout=False,
    )
    assert "FIFO_ELABORATED" in out, out[-2000:]
