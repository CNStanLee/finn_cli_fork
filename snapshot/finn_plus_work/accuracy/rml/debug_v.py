import os, sys
sys.path[:0] = ["/mnt/data6/finn_plus_work/envs/fxt_extra", "/mnt/data6/finn_plus_work/finn-transformers", "/mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff"]
os.chdir("/mnt/data6/finn_plus_work/finn-transformers")
import numpy as np, onnx, torch, yaml
from onnx import numpy_helper
from lane_nm import lane_nm_mask
from radioml.model import Model
params = yaml.safe_load(open("radioml/params.yaml"))
m = Model(**params["model"]); m.load_state_dict(torch.load("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/model.pt", map_location="cpu")); m.eval()
g = onnx.load("/mnt/data6/finn_plus_work/pareto/rml/radioml_1of4_streamlined.onnx").graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
mm = {nd.name: init[nd.input[1]] for nd in g.node if nd.op_type == "MatMul" and nd.input[1] in init}
L = dict(m.named_modules())
for name, mmn in (("enc.1.mha.q_projection", "MatMul_1"), ("enc.1.mha.v_projection", "MatMul_3")):
    mod = L[name]
    qw = mod.quant_weight(); s0 = qw.scale.detach().clone(); w0 = (qw.value / qw.scale).detach().round().numpy()
    keep = lane_nm_mask(w0, 1, 4, 12)
    with torch.no_grad(): mod.weight.mul_(torch.tensor(keep, dtype=torch.float32))
    qw = mod.quant_weight(); s1 = qw.scale.detach(); w1 = (qw.value / qw.scale).detach().round().numpy()
    hw = mm[mmn].T
    print(name, "scale", s0.flatten()[:3].tolist(), "->", s1.flatten()[:3].tolist(), "scale shape", tuple(s0.shape))
    print("  zero pattern equal:", np.array_equal(w1 == 0, hw == 0), " values equal:", np.array_equal(w1, hw),
          " kept == original:", np.array_equal(w1[keep], w0[keep]), " hw kept == original:", np.array_equal(hw[keep], w0[keep]))
    print("  weight quant:", type(mod.weight_quant).__name__, getattr(mod.weight_quant, 'quant_injector', None).__name__ if hasattr(mod.weight_quant, 'quant_injector') else '')
