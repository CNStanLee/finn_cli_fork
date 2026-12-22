"""2026-12-17, after ablation/x31/one_layer.py: one layer of ResNet-18 with the dense weights pruned 1:4 in lanes of stride 36 (not retrained) as an N:M unit, out of context, ZCU104, 5 ns.
usage (as finn run script): LAYER=MVAU_rtl_1 PE=64 SIMD=24 OUT=<json> [RAM=auto|block|distributed]"""
import json, os, time
import numpy as np
from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.transformation.general import GiveUniqueNodeNames
from qonnx.transformation.infer_datatypes import InferDataTypes
from finn.transformation.fpgadataflow.create_stitched_ip import CreateStitchedIP
from finn.transformation.fpgadataflow.hlssynth_ip import HLSSynthIP
from finn.transformation.fpgadataflow.minimize_accumulator_width import MinimizeAccumulatorWidth
from finn.transformation.fpgadataflow.prepare_ip import PrepareIP
from finn.transformation.fpgadataflow.specialize_layers import SpecializeLayers, SpecializeSparseMVAU
from finn.transformation.fpgadataflow.synth_ooc import SynthOutOfContext
from tests.fpgadataflow.test_fpgadataflow_mvau import make_single_fclayer_modelwrapper

PART, CLK = "xczu7ev-ffvc1156-2-e", 5.0
src = ModelWrapper("/mnt/data6/finn_plus_work/ablation/stride36/save_nm_s36@12000/output/intermediate_models/step_minimize_bit_width.onnx")
node = src.get_node_from_name(os.environ["LAYER"])
a = getCustomOp(node)
w = src.get_initializer(node.input[1])
idt, wdt = a.get_nodeattr("inputDataType"), a.get_nodeattr("weightDataType")
pe, simd = int(os.environ["PE"]), int(os.environ["SIMD"])
print("source", w.shape, idt, wdt, a.get_nodeattr("accDataType"), a.get_nodeattr("PE"), a.get_nodeattr("SIMD"), a.get_nodeattr("sfcsr_beats"), a.get_nodeattr("sfcsr_regroup"), a.get_nodeattr("sfcsr_short_index"), a.get_nodeattr("resType"), a.get_nodeattr("ram_style"))
m = make_single_fclayer_modelwrapper(w, 1, 1, DataType[wdt], DataType[idt], DataType["INT32"], None, None)
m = m.transform(MinimizeAccumulatorWidth()).transform(InferDataTypes()).transform(SpecializeLayers(PART))
d = getCustomOp(m.graph.node[0])
d.set_nodeattr("PE", pe)
d.set_nodeattr("SIMD", simd)
m = m.transform(SpecializeSparseMVAU(min_speedup=0, regroup=True, short_index=True)).transform(GiveUniqueNodeNames())
i = getCustomOp(m.graph.node[0])
assert i.get_nodeattr("weight_format") == "sfcsr"
i.set_nodeattr("ram_style", os.environ.get("RAM", "auto"))
depth, width = i._weight_memory_shape()
r = {"layer": node.name, "pe": pe, "simd": simd, "beats": int(i.get_nodeattr("sfcsr_beats")), "regroup": i.get_nodeattr("sfcsr_regroup"), "short": i.get_nodeattr("sfcsr_short_index"),
     "mem": [int(depth), int(width)], "ram": os.environ.get("RAM", "auto"), "acc": i.get_output_datatype().bitwidth(), "est": {k: float(v) for k, v in i.node_res_estimation(PART).items()}}
t = time.time()
m = m.transform(PrepareIP(PART, CLK)).transform(HLSSynthIP()).transform(CreateStitchedIP(PART, CLK)).transform(SynthOutOfContext(PART, CLK))
r["synth"] = eval(m.get_metadata_prop("res_total_ooc_synth"))  # noqa: S307
r["seconds"] = round(time.time() - t)
json.dump(r, open(os.environ["OUT"], "w"))
print("RESULT", json.dumps(r))
