"""Generate the sparse variant of one layer of a built model, with and without regrouped rows,
and print its folding and estimates. usage: gen_layer.py <model.onnx> <node name> <budget> <out dir>"""
import sys
from pathlib import Path

from finn.util.settings import initialize_dummy_settings

initialize_dummy_settings()

from qonnx.core.modelwrapper import ModelWrapper  # noqa: E402
from qonnx.custom_op.registry import getCustomOp  # noqa: E402

from finn.transformation.fpgadataflow.specialize_layers import (  # noqa: E402
    SpecializeSparseMVAU,
    lut_equivalents,
)

PART = "xczu7ev-ffvc1156-2-e"
path, name, budget, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
for regroup in (False, True):
    model = ModelWrapper(path)
    # keep only the decision for the one layer: all others are left alone by a huge gain
    index = [n.name for n in model.graph.node].index(name)
    dense = getCustomOp(model.graph.node[index])
    dres = dense.node_res_estimation(PART)
    model = model.transform(
        SpecializeSparseMVAU(1.0, target_cycles_per_frame=budget, mvau_wwidth_max=80, fpgapart=PART, regroup=regroup)
    )
    node = model.graph.node[index]
    inst = getCustomOp(node)
    if node.op_type != "MVAU_rtl" or inst.get_nodeattr("weight_format") != "sfcsr":
        print(f"regroup={regroup}: kept dense")
        continue
    d = out / ("regroup" if regroup else "plain")
    d.mkdir(parents=True, exist_ok=True)
    inst.set_nodeattr("code_gen_dir_ipgen", str(d))
    inst.generate_hdl(model, PART, 5.0)
    res = inst.node_res_estimation(PART)
    (d / "top.txt").write_text(inst.get_nodeattr("gen_top_module"))
    print(f"regroup={regroup}: PE={inst.get_nodeattr('PE')} SIMD={inst.get_nodeattr('SIMD')} regroup attr={inst.get_nodeattr('sfcsr_regroup')} "
          f"beats={inst.get_nodeattr('sfcsr_beats')} cycles={inst.get_exp_cycles()} word={inst.get_instream_width(1)} bits "
          f"est LUT={res['LUT']} BRAM18={res['BRAM_18K']} cost={lut_equivalents(res):.0f} | dense LUT={dres['LUT']} BRAM18={dres['BRAM_18K']} cost={lut_equivalents(dres):.0f}")
