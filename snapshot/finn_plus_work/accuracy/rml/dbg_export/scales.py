# Scales of the embedding output quantizer and the quantizers of the positional-encoding add, shipped vs fine-tuned
import sys
sys.path[:0] = ["/mnt/data6/finn_plus_work/envs/fxt_extra", "/mnt/data6/finn_plus_work/finn-transformers"]
import os
os.chdir("/mnt/data6/finn_plus_work/finn-transformers")
import torch, yaml  # noqa: E401
from radioml.model import Model
params = yaml.safe_load(open("radioml/params.yaml"))
x = torch.randn(4, 1, 1024, 2) * 0.01
for tag, p in (("shipped", "/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/model.pt"),
               ("ft_1of4", "/mnt/data6/finn_plus_work/accuracy/rml/ft_1of4/model.pt"),
               ("ft_dense", "/mnt/data6/finn_plus_work/accuracy/rml/ft_dense/model.pt")):
    m = Model(**params["model"]); m(x); m.load_state_dict(torch.load(p, map_location="cpu")); m.eval()
    out = {}
    for name, mod in m.named_modules():
        if hasattr(mod, "act_quant") and hasattr(mod, "quant_act_scale"):
            try:
                out[name] = float(mod.quant_act_scale().reshape(-1)[0])
            except Exception as e:
                out[name] = str(e)[:40]
    keys = [k for k in out if k.startswith("emb") or k.startswith("enc.0")][:8]
    print(tag, {k: out[k] for k in keys})
