# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
"""Order of the commands that create the cells of a stitched IP."""

from __future__ import annotations

import pytest

from pathlib import Path

from finn.transformation.fpgadataflow.create_stitched_ip import (
    holds_packaged_ip,
    order_create_cmds,
)


@pytest.mark.fpgadataflow
def test_files_first_and_once() -> None:
    """All files come first, each once; the saves between the cells are gone, the rest stays."""
    cmds = [
        "add_files -norecurse /a/fifo_0.v",
        "add_files -norecurse /lib/fifo.sv",
        "create_bd_cell -type module -reference fifo_0 fifo_0",
        "create_bd_cell -type hier mvau_0",
        "add_files -norecurse /a/mvau_0.v",
        "create_bd_cell -type hier -reference mvau_0 /mvau_0/mvau_0",
        "set_property CONFIG.X {1} [get_bd_cells /mvau_0/mvau_0]",
        "save_bd_design",
        "add_files -norecurse /a/fifo_1.v",
        "add_files -norecurse /lib/fifo.sv",
        "create_bd_cell -type module -reference fifo_1 fifo_1",
    ]
    assert order_create_cmds(cmds) == [
        "add_files -norecurse [list /a/fifo_0.v /lib/fifo.sv /a/mvau_0.v /a/fifo_1.v]",
        cmds[2],
        cmds[3],
        cmds[5],
        cmds[6],
        cmds[10],
    ]


@pytest.mark.fpgadataflow
def test_other_commands_untouched() -> None:
    """Copies of files stay where they are, and so does everything around inner block designs."""
    copy = "add_files -copy_to ./ip -norecurse /a/tap.v"
    cmds = ["create_bd_cell -type ip -vlnv a:b:c:1.0 c_0", copy]
    assert order_create_cmds(cmds) == cmds
    cmds = ["add_files -norecurse /a/x.v", 'create_bd_design "body"', "save_bd_design"]
    assert order_create_cmds(cmds) == cmds
    assert order_create_cmds([]) == []


@pytest.mark.fpgadataflow
def test_repositories_with_an_ip(tmp_path: Path) -> None:
    """A folder counts as repository when an IP is packaged at any depth below it."""
    (tmp_path / "rtl").mkdir()
    (tmp_path / "rtl" / "fifo.v").touch()
    (tmp_path / "hls" / "sol1" / "impl" / "ip").mkdir(parents=True)
    (tmp_path / "hls" / "sol1" / "impl" / "ip" / "component.xml").touch()
    assert not holds_packaged_ip(tmp_path / "rtl")
    assert holds_packaged_ip(tmp_path / "hls")
