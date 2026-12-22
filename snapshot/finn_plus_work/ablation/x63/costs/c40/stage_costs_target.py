# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Costs that the selection compares, layer by layer, with the final code (tree x63), with the bound of the flow (interval of the dense folding).
usage: stage_costs63.py <specialized model> <part> <wwidth_max> <out.json> <cycles per frame ...>"""
import copy, json, logging, sys
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
import finn.transformation.fpgadataflow.specialize_layers as sl
from finn.analysis.fpgadataflow.exp_cycles_per_layer import exp_cycles_per_layer
from finn.transformation.fpgadataflow.fuse_unrolled_layers import UnrollFusedSegments, _input_vectors
from finn.transformation.fpgadataflow.set_folding import SetFolding
logging.disable(logging.WARNING)
path, part, wwidth, out = sys.argv[1:5]; base = ModelWrapper(path); rows = []
for T in map(int, sys.argv[5:]):
    m = copy.deepcopy(base).transform(SetFolding(T, mvau_wwidth_max=int(wwidth), two_pass_relaxation=True))
    bound = T  # all cycles of the target instead of the interval of the dense folding
    dense = {n.name: getCustomOp(n).node_res_estimation(part) for n in m.graph.node if n.op_type.startswith("MVAU")}
    m = m.transform(sl.SpecializeSparseMVAU(2.0, target_cycles_per_frame=bound, mvau_wwidth_max=int(wwidth), fpgapart=part, regroup=True, short_index=True, reorder=True, lutram_depth=64))
    sel = UnrollFusedSegments(part, 5.0)
    for ci, chain in enumerate(sel._chains(m)):
        pick, cost = sel.choose(chain)
        for si, (s, u) in enumerate(zip(chain, pick)):
            i = getCustomOp(s.nodes[0]); a = lambda k: i.get_nodeattr(k); W = m.get_initializer(s.nodes[0].input[1]); sp = s.nodes[0].op_type == "MVAU_rtl" and a("weight_format") == "sfcsr"
            rows.append(dict(T=T, bound=int(bound), chain=ci, stage=si, name=s.nodes[0].name, MW=a("MW"), MH=a("MH"), nnz=int(np.count_nonzero(W)), folded=float(s.folded), fused=None if s.fused == float("inf") else float(s.fused), in_bits=s.in_bits, out_bits=s.out_bits, unrolled=bool(u), PE=a("PE"), SIMD=a("SIMD"),
                             sparse=bool(sp), beats=a("sfcsr_beats") if sp else None, window=a("sfcsr_window") if sp else None, reorder=list(a("sfcsr_reorder")) if sp else None, res={k: float(v) for k, v in i.node_res_estimation(part).items()}, act={k: float(v) for n in s.nodes[1:] for k, v in getCustomOp(n).node_res_estimation(part).items()}, dense={k: float(v) for k, v in dense[s.nodes[0].name].items()}))
            print(json.dumps({k: rows[-1][k] for k in ("T", "bound", "stage", "PE", "SIMD", "beats", "folded", "fused", "in_bits", "out_bits", "unrolled")}), flush=True)
    json.dump(rows, open(out, "w"))
