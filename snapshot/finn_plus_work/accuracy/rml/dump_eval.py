# first N samples of the evaluation split with the PyTorch predictions of the shipped dense model
import os, sys
sys.path[:0] = ["/mnt/data6/finn_plus_work/envs/fxt_extra", "/mnt/data6/finn_plus_work/finn-transformers"]
os.chdir("/mnt/data6/finn_plus_work/finn-transformers")
import h5py, numpy as np, torch, yaml
from radioml.dataset import get_datasets
from radioml.model import Model
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
N = int(sys.argv[1]); out = sys.argv[2]
params = yaml.safe_load(open("radioml/params.yaml"))
_, _, ev = get_datasets(path="/mnt/data6/datasets/radioml/GOLD_XYZ_OSC.0001_1024.hdf5", **params["dataset"])
idx = np.asarray(ev.indices)[:N]
order = np.argsort(idx)
x = np.empty((N, 1024, 2), np.float32)
with h5py.File("/mnt/data6/datasets/radioml/GOLD_XYZ_OSC.0001_1024.hdf5") as f:
    x[order] = f["X"][np.sort(idx)]
y = ev.cls[idx]
m = Model(**params["model"]); m.load_state_dict(torch.load("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/model.pt", map_location="cpu"))
m.eval()
with torch.no_grad():
    logits_gpu = torch.cat([m.cuda()(torch.tensor(x[k:k+500]).view(-1, 1, 1024, 2).cuda()).cpu() for k in range(0, N, 500)]).numpy()
    logits_cpu = torch.cat([m.cpu()(torch.tensor(x[k:k+500]).view(-1, 1, 1024, 2)) for k in range(0, N, 500)]).numpy()
shipped = np.loadtxt("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/classes.csv", delimiter=",", skiprows=1, dtype=np.int64)[:N]
np.savez(out, x=x, y=y, torch_gpu=logits_gpu.argmax(-1), torch_cpu=logits_cpu.argmax(-1), shipped=shipped[:, 1])
print("gpu acc", (logits_gpu.argmax(-1) == y).mean(), "cpu acc", (logits_cpu.argmax(-1) == y).mean(), "shipped acc", (shipped[:, 1] == y).mean(),
      "gpu==cpu", (logits_gpu.argmax(-1) == logits_cpu.argmax(-1)).mean(), "gpu==shipped", (logits_gpu.argmax(-1) == shipped[:, 1]).mean())
