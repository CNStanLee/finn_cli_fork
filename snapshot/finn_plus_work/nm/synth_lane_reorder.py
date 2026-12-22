"""Synthesize one variant of a single MVAU out of context, to check the estimates the
threshold sweep relies on.

The point is given as JSON in the environment variable POINT:
  {"mw", "mh", "wbits", "sparsity", "budget", "variant": "dense"|"sparse"|"da",
   "impl": "auto"|"hls", "pattern": "random", "fold": [PE, SIMD] (sparse only, optional),
   "out": "<result file>"}
Run with: POINT='...' finn run synth_point.py --build-path <dir> --skip-dep-update --batch
"""
import os
import sys
import json
import time
import numpy as np
from qonnx.core.datatype import DataType
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes

from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.minimize_accumulator_width import MinimizeAccumulatorWidth
from finn.transformation.fpgadataflow.minimize_weight_bit_width import MinimizeWeightBitWidth
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.set_folding import SetFolding
from finn.transformation.fpgadataflow.specialize_layers import (
    SpecializeDAMVAU,
    SpecializeLayers,
    SpecializeSparseMVAU,
    lut_equivalents,
)
from finn.transformation.fpgadataflow.synth_ooc import SynthOutOfContext
from tests.fpgadataflow.test_fpgadataflow_mvau import make_single_fclayer_modelwrapper

PART = "xczu7ev-ffvc1156-2-e"
CLK = 5.0
WWIDTH_MAX = 36


def make_weights(mw, mh, wbits, sparsity, seed, pattern):
    """The weights of sweep.py."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((mw, mh))
    mag = np.abs(g)
    if pattern == "balanced":
        keep = max(1, round((1 - sparsity) * mw))
        order = np.argsort(-mag, axis=0)
        mask = np.zeros_like(mag, dtype=bool)
        np.put_along_axis(mask, order[:keep], True, axis=0)
    else:
        k = round(sparsity * g.size)
        mask = mag > (np.sort(mag, axis=None)[k - 1] if k > 0 else -1)
    qmax = 2 ** (wbits - 1) - 1
    q = np.round(g / mag.max() * qmax)
    q = np.where(q == 0, np.sign(g), q)
    q = (q * mask).astype(np.float32)
    i = np.unravel_index(np.argmax(mag), mag.shape)
    q[i] = qmax * np.sign(g[i])
    return q


p = json.loads(os.environ["POINT"])
mw, mh, wbits = p["mw"], p["mh"], p["wbits"]
# the masks of nm_sfcsr.py: "lane" keeps N of every M input words of a lane, "adj" N of every
# M consecutive inputs, "random" the largest magnitudes of the whole matrix
sys.path.insert(0, "/mnt/data6/finn_plus_work/nm")
from nm_masks import masks, quantize  # noqa: E402

stride = max(d for d in range(1, WWIDTH_MAX // wbits + 1) if mw % d == 0)
g, all_masks = masks(mw, mh, p["n"], p["m"], stride)
weights = quantize(g, all_masks[p["mask"]], wbits)
model = make_single_fclayer_modelwrapper(
    weights, 1, 1, DataType[f"INT{wbits}"], DataType[f"UINT{wbits}"], DataType["INT32"], None, None
)
if p.get("impl", "auto") != "auto":
    getCustomOp(model.graph.node[0]).set_nodeattr("preferred_impl_style", p["impl"])
model = model.transform(MinimizeWeightBitWidth())
model = model.transform(MinimizeAccumulatorWidth())
model = model.transform(InferDataTypes())
model = model.transform(SpecializeLayers(PART))
model = model.transform(SetFolding(p["budget"], mvau_wwidth_max=WWIDTH_MAX))
dense = getCustomOp(model.graph.node[0])
achieved = int(dense.calc_wmem())

if p["variant"] == "sparse":
    if "fold" in p:
        dense.set_nodeattr("PE", p["fold"][0])
        dense.set_nodeattr("SIMD", p["fold"][1])
        model = model.transform(
            SpecializeSparseMVAU(min_speedup=0, regroup=True, short_index=p.get("short_index", False), reorder=True)
        )
    else:
        model = model.transform(
            SpecializeSparseMVAU(
                0.0, target_cycles_per_frame=achieved, mvau_wwidth_max=WWIDTH_MAX,
                fpgapart=None, regroup=True, short_index=p.get("short_index", False), reorder=True,
            )
        )
    assert getCustomOp(model.graph.node[0]).get_nodeattr("weight_format") == "sfcsr"
elif p["variant"] == "da":
    node = model.graph.node[0]
    new_node, new_inst = SpecializeDAMVAU._da_variant(node)
    new_inst.set_nodeattr("PE", mh)
    new_inst.set_nodeattr("SIMD", mw)
    new_inst.prepare_da_solution(model, CLK)
    model.graph.node.insert(0, new_node)
    model.graph.node.remove(node)

model = model.transform(GiveUniqueNodeNames())
node = model.graph.node[0]
inst = getCustomOp(node)
est = inst.node_res_estimation(PART)
result = {
    **p,
    "op": node.op_type,
    "pe": inst.get_nodeattr("PE"),
    "simd": inst.get_nodeattr("SIMD"),
    "cycles": int(inst.get_exp_cycles()),
    "nonzeros": int(np.count_nonzero(weights)),
    "est": {k: float(v) for k, v in est.items()},
    "est_eq": float(lut_equivalents(est)),
    "streams": int(inst.get_instream_width(0) + inst.get_outstream_width(0)),
}
if node.op_type == "MVAU_rtl" and inst.get_nodeattr("weight_format") == "sfcsr":
    result["beats"] = int(inst.get_nodeattr("sfcsr_beats"))
    result["regroup"] = int(inst.get_nodeattr("sfcsr_regroup"))
    result["short_index"] = int(inst.get_nodeattr("sfcsr_short_index"))
start = time.time()
model = model.transform(PrepareIP(PART, CLK))
model = model.transform(HLSSynthIP())
model = model.transform(CreateStitchedIP(PART, CLK))
model = model.transform(SynthOutOfContext(PART, CLK))
result["synth"] = eval(model.get_metadata_prop("res_total_ooc_synth"))  # noqa: S307
result["seconds"] = round(time.time() - start)
with open(p["out"], "w") as f:
    json.dump(result, f)
print("RESULT", json.dumps(result))
