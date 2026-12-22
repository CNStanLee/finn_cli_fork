# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""X64 (2026-12-22): a dense 3-bit matrix unit of ResNet-18 at the folding for 12,000 FPS with its multipliers in DSP blocks (or in LUTs), placed and routed alone on the U55C.
The dense baseline multiplies in LUTs at three bits; this tells what it would take if it used the DSP blocks of the device.  POINT = {"mw", "mh", "pe", "simd", "impl": "rtl"|"hls", "res": "dsp"|"lut", "out"}"""
import json, os, time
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
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers
from finn.transformation.fpgadataflow.synth_ooc import SynthOutOfContext
from tests.fpgadataflow.test_fpgadataflow_mvau import make_single_fclayer_modelwrapper
PART, CLK = "xcu55c-fsvh2892-2L-e", 5.0; p = json.loads(os.environ["POINT"]); rng = np.random.default_rng(0)
w = rng.integers(-3, 4, size=(p["mw"], p["mh"])).astype(np.float32)
m = make_single_fclayer_modelwrapper(w, p["pe"], p["simd"], DataType["INT3"], DataType["UINT3"], DataType["INT32"], None, None)
i = getCustomOp(m.graph.node[0]); i.set_nodeattr("preferred_impl_style", p["impl"]); i.set_nodeattr("resType", p["res"])
for t in (MinimizeWeightBitWidth(), MinimizeAccumulatorWidth(), InferDataTypes(), SpecializeLayers(PART), GiveUniqueNodeNames()): m = m.transform(t)
n = m.graph.node[0]; i = getCustomOp(n); r = {**p, "op": n.op_type, "resType": i.get_nodeattr("resType"), "cycles": int(i.get_exp_cycles()), "est": {k: float(v) for k, v in i.node_res_estimation(PART).items()}}; print(r, flush=True); t0 = time.time()
for t in (PrepareIP(PART, CLK), HLSSynthIP(), CreateStitchedIP(PART, CLK), SynthOutOfContext(PART, CLK)): m = m.transform(t)
r["synth"] = eval(m.get_metadata_prop("res_total_ooc_synth")); r["seconds"] = round(time.time() - t0)  # noqa: S307
json.dump(r, open(p["out"], "w")); print("RESULT", json.dumps(r))
