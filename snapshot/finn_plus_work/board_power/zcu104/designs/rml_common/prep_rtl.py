#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Source list for an RTL simulation of a RadioML stitched IP (pareto/rml/build_*/output/stitched_ip).

usage (FINN env, PYTHONPATH of paper-rml2): prep_rtl.py BUILD_DIR OUT_DIR [HLS_DIR]
writes OUT_DIR/srcs.txt (one path per line) and OUT_DIR/prep_report.txt.

Paths of all_verilog_srcs.txt that still exist are used as they are. When the build's FINN_TMP has been cleaned
(build_dense: the code_gen_ipgen_* directories and the stitched project were deleted after the OOC run):
  - files of the stitched project are taken from output/stitched_ip (the copy of that project),
  - files of a code_gen directory are taken from output/stitched_ip/ip/src (the packaged IP keeps a copy of every
    HDL file, but not the memory initialisation files),
  - the memory initialisation files (MVAU_rtl memblock.dat, Thresholding_rtl *_threshs_*.dat) are regenerated with
    FINN's own generate_hdl from the build's step_create_stitched_ip.onnx into OUT_DIR/regen/<code_gen dir name>/,
    and the HDL files that name the old directory are copied to OUT_DIR/patched/ with the path replaced;
  - the ROM files of HLS nodes (<code_gen dir>/project_<node>/sol1/impl/ip/hdl/verilog/*.dat) are taken from
    HLS_DIR/<code_gen dir name>/project_<node>/sol1/syn/verilog/ (FINN's HLS code of the node synthesised again,
    regen_hls.py); every Verilog file of the node in the stitched project must equal the regenerated one (apart
    from the $readmemh directory), and with CHECK=1 the .dat files must equal the build's where they exist.
With CHECK=1 the .dat files are regenerated also for a build whose files exist, and compared with them (to show
that the regeneration reproduces FINN's files)."""
import os
import re
import sys
from pathlib import Path

from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

from finn.util.settings import get_settings, initialize_dummy_settings

initialize_dummy_settings()

b, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
hls_dir = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=True)
st = b / "output" / "stitched_ip"
srcs = (st / "all_verilog_srcs.txt").read_text().split()
proj = re.compile(r"^(.*/FINN_TMP/vivado_stitch_proj_[^/]+)/(.*)$")
cg = re.compile(r"^(.*/FINN_TMP/(code_gen_ipgen_[^/]+))/([^/]+)$")
rep, final, gone_dirs = [f"finn-rtllib of the regeneration: {get_settings().finn_rtllib}"], [], set()
for s in srcs:
    if Path(s).is_file():
        final.append(s)
        continue
    m = proj.match(s)
    if m and (st / m.group(2)).is_file():
        final.append(str(st / m.group(2)))
        continue
    m = cg.match(s)
    if m and (st / "ip" / "src" / m.group(3)).is_file():
        final.append(str(st / "ip" / "src" / m.group(3)))
        gone_dirs.add(m.group(1))
        continue
    sys.exit(f"cannot find a copy of {s}")
rep.append(f"{len(srcs)} sources, {len(srcs) - sum(1 for s in srcs if Path(s).is_file())} replaced by copies")

# every code_gen directory named in an HDL file (memory initialisation paths) that no longer exists
names = set()
for f in final:
    for d in re.findall(r"(/[^\"\s]*/FINN_TMP/code_gen_ipgen_[^/\"\s]+)", Path(f).read_text(errors="replace")):
        if not Path(d).is_dir():
            names.add(d)
check = os.environ.get("CHECK") == "1"
model = ModelWrapper(str(b / "output" / "intermediate_models" / "step_create_stitched_ip.onnx"))
regen = {}
for n in model.graph.node:
    if n.op_type not in ("MVAU_rtl", "Thresholding_rtl"):
        continue
    inst = getCustomOp(n)
    old = inst.get_nodeattr("code_gen_dir_ipgen")
    if old not in names and not check:
        continue
    new = out / "regen" / Path(old).name
    new.mkdir(parents=True, exist_ok=True)
    inst.set_nodeattr("code_gen_dir_ipgen", str(new))
    inst.generate_hdl(model, "xczu7ev-ffvc1156-2-e", 5.0)
    regen[old] = new
    dats = sorted(new.glob("*.dat"))
    line = f"{n.name}: {len(dats)} .dat regenerated in {new}"
    if Path(old).is_dir():
        same = all((Path(old) / d.name).is_file() and (Path(old) / d.name).read_bytes() == d.read_bytes() for d in dats)
        line += f"; identical to FINN's files: {same}"
        if not same:
            rep.append(line)
            sys.exit("\n".join(rep) + "\nREGENERATION DIFFERS")
    # the regenerated wrapper must equal the packaged copy apart from the directory
    wr = [p for p in new.glob("*.v")]
    for w in wr:
        cp = st / "ip" / "src" / w.name
        if cp.is_file():
            a = w.read_text().replace(str(new), "@D@").replace("\"./", "\"@D@/")
            c = cp.read_text().replace(old, "@D@")
            line += f"; wrapper {w.name} equal to the packaged copy: {a == c}"
            if a != c:
                rep.append(line)
                sys.exit("\n".join(rep) + "\nWRAPPER DIFFERS")
    rep.append(line)
# HLS nodes: ROM files from the HLS synthesis run again (regen_hls.py)
def norm(s):
    return re.sub(r'\$readmemh\("[^"]*/', '$readmemh("', s)


hls_map = {}
if hls_dir is not None:
    for nd in sorted(hls_dir.glob("code_gen_ipgen_*")):
        old = None
        for f in final:
            m = re.search(r"(/[^\"\s]*/FINN_TMP/" + re.escape(nd.name) + r")/", Path(f).read_text(errors="replace"))
            if m:
                old = m.group(1)
                break
        if old is None and not check:
            continue
        for proj in nd.glob("project_*"):
            syn = proj / "sol1" / "syn" / "verilog"
            node_files = [f for f in final if "/ipshared/" in f and Path(f).name.startswith(proj.name[len("project_"):] + "_")
                          or Path(f).name == proj.name[len("project_"):] + ".v"]
            nsame = 0
            for f in node_files:
                g = syn / Path(f).name
                if g.is_file():
                    if norm(g.read_text(errors="replace")) != norm(Path(f).read_text(errors="replace")):
                        sys.exit("\n".join(rep) + f"\nHLS VERILOG DIFFERS: {f} vs {g}")
                    nsame += 1
            dats = sorted(syn.glob("*.dat"))
            line = f"{proj.name[len('project_'):]}: HLS synthesised again in {proj}; {nsame} Verilog files equal to the build's; {len(dats)} .dat"
            if old and Path(old).is_dir():
                ref = Path(old) / proj.name / "sol1" / "impl" / "ip" / "hdl" / "verilog"
                same = all((ref / d.name).is_file() and (ref / d.name).read_bytes() == d.read_bytes() for d in dats)
                line += f"; .dat identical to FINN's files: {same}"
                if not same:
                    sys.exit("\n".join(rep + [line]) + "\nHLS DAT DIFFERS")
            if old:
                hls_map[f"{old}/{proj.name}/sol1/impl/ip/hdl/verilog"] = str(syn)
            rep.append(line)
for o in list(names):
    if any(k.startswith(o + "/") for k in hls_map):
        names.discard(o)
missing = names - set(regen)
if missing:
    sys.exit(f"no regeneration for {sorted(missing)}")
# patch the HDL files that name a deleted directory
pd = out / "patched"
pd.mkdir(exist_ok=True)
res = []
for f in final:
    t = Path(f).read_text(errors="replace")
    hit = [o for o in names if o in t]
    hh = [o for o in hls_map if o in t]
    if hit or hh:
        for o in hh:
            t = t.replace(o, hls_map[o])
        for o in hit:
            t = t.replace(o, str(regen[o]))
        q = pd / Path(f).name
        assert not q.exists(), q
        q.write_text(t)
        res.append(str(q))
    else:
        res.append(f)
for f in res:   # nothing may still read a file that does not exist
    for q in re.findall(r'\$readmemh\("([^"]+)"', Path(f).read_text(errors="replace")):
        assert Path(q).is_file(), f"{f} reads {q}, which does not exist"
res = [r for r in res if r.endswith("_pkg.sv")] + [r for r in res if not r.endswith("_pkg.sv")]
(out / "srcs.txt").write_text("\n".join(res) + "\n")
rep.append(f"{len(names)} deleted code_gen directories regenerated, {sum(1 for r in res if r.startswith(str(pd)))} files patched")
(out / "prep_report.txt").write_text("\n".join(rep) + "\n")
print("\n".join(rep))
