# Copyright (C) 2026, Changhong Li
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from collections import namedtuple
from pathlib import Path

import finn.transformation.fpgadataflow.simulation_build as simulation_build
from finn.transformation.fpgadataflow.simulation_build import available_memory_gib

GIB = 1024**3
VirtualMemory = namedtuple("VirtualMemory", ["available", "free"])


@pytest.fixture
def system_memory(monkeypatch):
    """50 GiB available, of which only 2 GiB are free (the rest is page cache)."""
    monkeypatch.setattr(
        simulation_build.psutil, "virtual_memory", lambda: VirtualMemory(50 * GIB, 2 * GIB)
    )


def make_cgroups(tmp_path: Path, limits: dict[str, tuple[str, int]]) -> tuple[Path, Path]:
    """Write a fake /proc/self/cgroup for a process in user.slice/job.scope and the
    memory.max / memory.current files of the given groups."""
    root = tmp_path / "cgroup"
    for group, (limit, current) in limits.items():
        (root / group).mkdir(parents=True, exist_ok=True)
        (root / group / "memory.max").write_text(f"{limit}\n")
        (root / group / "memory.current").write_text(f"{current}\n")
    (root / "user.slice" / "job.scope").mkdir(parents=True, exist_ok=True)
    proc = tmp_path / "proc_self_cgroup"
    proc.write_text("0::/user.slice/job.scope\n")
    return proc, root


@pytest.mark.util
def test_available_memory_counts_the_page_cache(system_memory, tmp_path):
    proc, root = make_cgroups(
        tmp_path, {"user.slice": ("max", 0), "user.slice/job.scope": ("max", 0)}
    )
    assert available_memory_gib(proc, root) == pytest.approx(50)


@pytest.mark.util
def test_available_memory_respects_the_limit_of_the_own_group(system_memory, tmp_path):
    proc, root = make_cgroups(tmp_path, {"user.slice/job.scope": (str(20 * GIB), 5 * GIB)})
    assert available_memory_gib(proc, root) == pytest.approx(15)


@pytest.mark.util
def test_available_memory_respects_the_limit_of_a_parent_group(system_memory, tmp_path):
    proc, root = make_cgroups(
        tmp_path,
        {"user.slice": (str(12 * GIB), 4 * GIB), "user.slice/job.scope": (str(20 * GIB), 1 * GIB)},
    )
    assert available_memory_gib(proc, root) == pytest.approx(8)


@pytest.mark.util
def test_available_memory_without_cgroup_v2(system_memory, tmp_path):
    proc = tmp_path / "proc_self_cgroup"
    proc.write_text("12:memory:/user.slice\n1:name=systemd:/user.slice\n")
    assert available_memory_gib(proc, tmp_path / "cgroup") == pytest.approx(50)
    assert available_memory_gib(tmp_path / "missing", tmp_path / "cgroup") == pytest.approx(50)
