"""Quantisation-aware training of the JSC MLP (16-64-32-32-5) with fixed-point (power-of-two)
scales for weights and activations, no batch norm, and magnitude pruning. Exports the exact
integer network:
    acc = W_int @ x_int + b_int;  y = clip((acc + 2^(s-1)) >> s, 0, 2^A - 1)   (last layer: acc)
which is a MatMul / MultiThreshold chain with equally spaced thresholds in FINN's terms.

usage: train.py NAME --wb 4 --ab 4 --sp 0.8 [--ib 8 --if 5 --epochs 60 --hidden 64,32,32 --l1 0 --seed 0]
"""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--wb", type=int, default=4)
p.add_argument("--ab", type=int, default=4)
p.add_argument("--sp", type=float, default=0.8)
p.add_argument("--ib", type=int, default=8)
p.add_argument("--if", dest="fi", type=int, default=5)
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--hidden", default="64,32,32")
p.add_argument("--l1", type=float, default=0.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=6)
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--data", default="jsc", help="jsc, or unsw: UNSW-NB15 with 593 binary inputs and one output")
p.add_argument("--pre", type=int, default=6, help="epochs of float training before the quantisation")
p.add_argument("--pot", action="store_true", help="weights are zero or plus/minus a power of two")
p.add_argument("--digits", type=int, default=0, help="weights have at most this many nonzero signed digits (CSD) within wb bits")
p.add_argument("--glob", action="store_true", help="prune by magnitude over all layers at once (scaled by the largest weight of a layer)")
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(a.threads)
UNSW = a.data == "unsw"
if UNSW:
    d = np.load("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")
    xtr, ytr = torch.from_numpy(d["train"][:, :-1].astype(np.float32)), torch.from_numpy(d["train"][:, -1].astype(np.int64))
    xte, yte = torch.from_numpy(d["test"][:, :-1].astype(np.float32)), torch.from_numpy(d["test"][:, -1].astype(np.int64))
    a.ib, a.fi = 1, 0  # the inputs are single bits
else:
    d = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
    xtr, ytr, xte, yte = (torch.from_numpy(d[k]) for k in ("xtr", "ytr", "xte", "yte"))
sizes = [xtr.shape[1]] + [int(h) for h in a.hidden.split(",")] + [1 if UNSW else 5]


def predict(out):
    return (out[:, 0] > 0).long() if out.shape[1] == 1 else out.argmax(1)


def loss_fn(out, y):
    return F.binary_cross_entropy_with_logits(out[:, 0], y.float()) if out.shape[1] == 1 else F.cross_entropy(out, y)
L = len(sizes) - 1


def ste(x, q):
    return x + (q - x).detach()


def csd_digits(n):
    n, c = abs(int(n)), 0
    while n:
        if n & 1:
            c += 1
            n += 1 if (n & 3) == 3 else -1
        n >>= 1
    return c


GRID = None
if a.digits:
    qm = 2 ** (a.wb - 1) - 1
    GRID = torch.tensor([v for v in range(-qm, qm + 1) if csd_digits(v) <= a.digits], dtype=torch.float32)


def quant_w(v):
    """Integer weights from scaled weights: uniform, with a budget of signed digits, or zero
    and plus/minus powers of two."""
    qmax = 2 ** (a.wb - 1) - 1
    if GRID is not None:
        g = GRID.to(v.dtype)
        hi = torch.bucketize(v.detach(), g).clamp(1, len(g) - 1)
        lo = hi - 1
        return torch.where((v - g[lo]).abs() <= (g[hi] - v).abs(), g[lo], g[hi])
    if not a.pot:
        return torch.clamp(torch.round(v), -qmax, qmax)
    m = v.abs()
    e = torch.clamp(torch.round(torch.log2(m.clamp(min=1e-9))), 0, a.wb - 2)
    return torch.where(m < 2**-0.5, torch.zeros_like(v), torch.sign(v) * 2**e)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.ModuleList(nn.Linear(sizes[i], sizes[i + 1]) for i in range(L))
        self.mask = [torch.ones_like(l.weight) for l in self.lin]
        self.fw = [None] * L   # fractional bits of the weights of each layer
        self.fa = [None] * L   # fractional bits of the activation after each hidden layer
        self.quant = False

    def qin(self, x):
        if UNSW:
            return x
        lim = 2 ** (a.ib - 1)
        return torch.clamp(torch.round(x * 2**a.fi), -lim, lim - 1) / 2**a.fi

    def qw(self, i):
        w = self.lin[i].weight * self.mask[i]
        if not self.quant:
            return w, self.lin[i].bias
        qmax = 2 ** (a.wb - 1) - 1
        fin = a.fi if i == 0 else self.fa[i - 1]
        wq = quant_w(w * 2 ** self.fw[i]) / 2 ** self.fw[i]
        bq = torch.round(self.lin[i].bias * 2 ** (fin + self.fw[i])) / 2 ** (fin + self.fw[i])
        return ste(w, wq), ste(self.lin[i].bias, bq)

    def forward(self, x, collect=None):
        x = self.qin(x)
        for i in range(L):
            w, b = self.qw(i)
            x = F.linear(x, w, b)
            if i < L - 1:
                if collect is not None:
                    collect.append(x.detach())
                if self.quant:
                    q = torch.clamp(torch.floor(x * 2 ** self.fa[i] + 0.5), 0, 2**a.ab - 1) / 2 ** self.fa[i]
                    x = ste(torch.clamp(x, 0, (2**a.ab - 1) / 2 ** self.fa[i]), q)
                else:
                    x = F.relu(x)
                if a.dropout:
                    x = F.dropout(x, a.dropout, self.training)
        return x


def accuracy(net, x, y):
    net.eval()
    with torch.no_grad():
        return float(sum((predict(net(x[i:i + 65536])) == y[i:i + 65536]).sum() for i in range(0, len(x), 65536))) / len(x)


def run(net, epochs, lr, sparsity=None, ramp=0):
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=a.wd)
    steps = epochs * (len(xtr) // 1024)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    step = 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr))
        for k in range(len(xtr) // 1024):
            if sparsity and step % 200 == 0 and ep < ramp:
                # cubic ramp of the sparsity, magnitudes within each layer
                cur = sparsity * (1 - (1 - step / (ramp * (len(xtr) // 1024))) ** 3)
                if a.glob:
                    mags = [l.weight.detach().abs() / l.weight.detach().abs().max() for l in net.lin]
                    allm = torch.cat([m.flatten() for m in mags])
                    kth = int(cur * allm.numel())
                    thr = allm.kthvalue(kth).values if kth > 0 else -1.0
                    net.mask = [(m > thr).float() for m in mags]
                else:
                    for i, l in enumerate(net.lin):
                        s = cur * (0.5 if i == L - 1 else 1.0)
                        mag = l.weight.detach().abs()
                        kth = int(s * mag.numel())
                        net.mask[i] = (mag > mag.flatten().kthvalue(kth).values).float() if kth > 0 else torch.ones_like(mag)
            idx = perm[k * 1024:(k + 1) * 1024]
            loss = loss_fn(net(xtr[idx]), ytr[idx])
            if a.l1:
                loss = loss + a.l1 * sum((l.weight * m).abs().sum() for l, m in zip(net.lin, net.mask))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
    return accuracy(net, xte, yte)


t0 = time.time()
net = Net()
acc_float = run(net, a.pre, 3e-3)
# calibrate the fixed-point formats on the float network
acts = []
with torch.no_grad():
    net(xtr[:65536], collect=acts)
for i, l in enumerate(net.lin):
    wmax = float(l.weight.detach().abs().quantile(0.999))
    net.fw[i] = a.wb - 1 - int(np.ceil(np.log2(wmax)))
    if i < L - 1:
        amax = float(acts[i].clamp(min=0).flatten()[:2_000_000].quantile(0.999))
        fin = a.fi if i == 0 else net.fa[i - 1]
        net.fa[i] = min(a.ab - int(np.ceil(np.log2(amax))), fin + net.fw[i] - 1)
net.quant = True
ramp = int(a.epochs * 0.6)
acc_q = run(net, a.epochs, 2e-3, a.sp, ramp)

# the integer network
layers, fin = [], a.fi
qmax = 2 ** (a.wb - 1) - 1
for i, l in enumerate(net.lin):
    w = quant_w((l.weight.detach() * net.mask[i]).double() * 2 ** net.fw[i]).numpy().astype(np.int64)
    b = np.round(l.bias.detach().numpy().astype(np.float64) * 2 ** (fin + net.fw[i])).astype(np.int64)
    shift = fin + net.fw[i] - net.fa[i] if i < L - 1 else 0
    layers.append((w, b, shift))
    fin = net.fa[i] if i < L - 1 else fin


def int_forward(x):
    lim = 2 ** (a.ib - 1)
    v = x.astype(np.int64) if UNSW else np.clip(np.round(x.astype(np.float64) * 2**a.fi), -lim, lim - 1).astype(np.int64)
    for i, (w, b, s) in enumerate(layers):
        v = v @ w.T + b
        if i < L - 1:
            v = np.clip((v + (1 << (s - 1))) >> s, 0, 2**a.ab - 1)
    return v


pred = int_forward(xte.numpy())
acc_int = float(((pred[:, 0] > 0) == yte.numpy()).mean()) if UNSW else float((pred.argmax(1) == yte.numpy()).mean())
nz = [int((w != 0).sum()) for w, _, _ in layers]
info = dict(name=a.name, wb=a.wb, ab=a.ab, sparsity=a.sp, ib=a.ib, fi=a.fi, sizes=sizes, acc_float=acc_float, acc_qat=acc_q, acc_int=acc_int,
            nonzeros=nz, weights=[int(w.size) for w, _, _ in layers], fw=net.fw, fa=net.fa[:-1], shifts=[s for _, _, s in layers],
            seconds=round(time.time() - t0), data=a.data, l1=a.l1, seed=a.seed, epochs=a.epochs, pot=a.pot, digits=a.digits, glob=a.glob)
np.savez(f"/mnt/data6/finn_plus_work/jsc/nets/{a.name}.npz", ib=a.ib, fi=a.fi, ab=a.ab, n=L, unsw=int(UNSW),
         **{f"w{i}": w for i, (w, _, _) in enumerate(layers)}, **{f"b{i}": b for i, (_, b, _) in enumerate(layers)},
         shifts=np.array([s for _, _, s in layers]))
json.dump(info, open(f"/mnt/data6/finn_plus_work/jsc/nets/{a.name}.json", "w"), indent=1)
print(json.dumps(info))
