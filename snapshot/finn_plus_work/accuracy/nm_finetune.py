"""Fine-tune a pruned QONNX ResNet-18 (CIFAR-100) at the level of its ONNX graph.

The graph is interpreted in PyTorch: Quant and Trunc nodes keep their exported scales,
zero points and bit widths (fake quantization with a straight-through estimator), so only
the float weights in front of the weight quantizers, the classifier bias and the batch-norm
parameters change. The N:M masks are those of the pruned model (its zero weights) and stay
fixed. The result is written back into the same initializers: the graph, and with it the
hardware the FINN+ flow builds from it, keeps its structure.

usage (GPU environment with torch and onnx):
  python nm_finetune.py PRUNED.onnx DENSE.onnx OUT.onnx [--epochs 60] [--lr 0.01] [--kd 0.5]
"""
import argparse
import json
import math
import pickle
import time

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

DATA = "/mnt/data6/archive/prj_bk1/SNOWS/CNN_pruning/datasets/cifar-100-python"
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def attrs(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def int_range(signed, narrow, bits):
    if signed:
        return -(2 ** (bits - 1)) + narrow, 2 ** (bits - 1) - 1
    return 0, 2**bits - 1 - narrow


def ste(x, fn):
    return x + (fn(x) - x).detach()


def fake_quant(x, scale, zp, bits, signed, narrow):
    lo, hi = int_range(signed, narrow, bits)
    z = torch.clamp(x / scale + zp, lo, hi)
    return (ste(z, torch.round) - zp) * scale


def fake_trunc(x, scale, zp, out_scale, out_bits, signed, narrow):
    y = ste(x / scale + zp, torch.round)
    ts = 2.0 ** torch.round(torch.log2(out_scale / scale))
    lo, hi = int_range(signed, narrow, out_bits)
    y = ste(torch.clamp(y / ts, lo, hi), torch.floor)
    return (y - zp / ts) * out_scale


class OnnxNet(torch.nn.Module):
    def __init__(self, model, masks=None):
        super().__init__()
        self.model = model
        self.nodes = list(model.graph.node)
        init = {i.name: numpy_helper.to_array(i).copy() for i in model.graph.initializer}
        trainable = set()
        for n in self.nodes:
            if n.op_type == "Quant" and n.input[0] in init:
                trainable.add(n.input[0])  # weights and biases in front of their quantizers
            if n.op_type == "BatchNormalization":
                trainable.update(n.input[1:3])
        self.key = {name: f"t{i}" for i, name in enumerate(sorted(init))}
        self.params = torch.nn.ParameterDict()
        for name, value in init.items():
            t = torch.tensor(value.astype(np.float32) if value.dtype == np.float64 else value)
            if name in trainable:
                self.params[self.key[name]] = torch.nn.Parameter(t.float())
            else:
                self.register_buffer(self.key[name], t)
        self.masks = {}
        for name, m in (masks or {}).items():
            self.register_buffer("m_" + self.key[name], torch.tensor(m, dtype=torch.float32))
            self.masks[name] = "m_" + self.key[name]
        self.inp = model.graph.input[0].name
        self.out = model.graph.output[0].name

    def value(self, name):
        k = self.key[name]
        v = self.params[k] if k in self.params else getattr(self, k)
        if name in self.masks:
            v = v * getattr(self, self.masks[name])
        return v

    def forward(self, x, keep=None):
        """Output of the graph, or with ``keep`` a dict of the named tensors."""
        env = {self.inp: x}

        def get(name):
            return env[name] if name in env else self.value(name)

        for n in self.nodes:
            env[n.output[0]] = self.compute(n, attrs(n), get)
        if keep is not None:
            return {k: env[k] for k in keep}
        return env[self.out]

    def compute(self, n, a, get):
        """Output of one node."""
        if n.op_type == "Quant":
            x, s, z, b = (get(i) for i in n.input)
            y = fake_quant(x, s, z, int(b.item()), a["signed"], a["narrow"])
        elif n.op_type == "Trunc":
            x, s, z, _, os_, ob = (get(i) for i in n.input)
            y = fake_trunc(x, s, z, os_, int(ob.item()), a.get("signed", 0), a.get("narrow", 0))
        elif n.op_type == "Conv":
            p = a.get("pads", [0, 0, 0, 0])
            assert p[0] == p[2] and p[1] == p[3]
            y = F.conv2d(get(n.input[0]), get(n.input[1]), get(n.input[2]) if len(n.input) > 2 else None,
                         stride=a.get("strides", [1, 1]), padding=p[:2], dilation=a.get("dilations", [1, 1]),
                         groups=a.get("group", 1))
        elif n.op_type == "BatchNormalization":
            x, w, b, rm, rv = (get(i) for i in n.input)
            y = F.batch_norm(x, rm, rv, w, b, self.training, 1.0 - a.get("momentum", 0.9), a.get("epsilon", 1e-5))
        elif n.op_type == "Relu":
            y = F.relu(get(n.input[0]))
        elif n.op_type == "Add":
            y = get(n.input[0]) + get(n.input[1])
        elif n.op_type == "AveragePool":
            assert not any(a.get("pads", [0])) and a.get("ceil_mode", 0) == 0
            y = F.avg_pool2d(get(n.input[0]), a["kernel_shape"], a["strides"])
        elif n.op_type == "Reshape":
            x = get(n.input[0])
            shape = [int(v) for v in get(n.input[1]).tolist()]
            shape[0] = x.shape[0]
            y = x.reshape(shape)
        elif n.op_type == "Gemm":
            x, w = get(n.input[0]), get(n.input[1])
            if a.get("transA", 0):
                x = x.t()
            if a.get("transB", 0):
                w = w.t()
            y = a.get("alpha", 1.0) * (x @ w)
            if len(n.input) > 2:
                y = y + a.get("beta", 1.0) * get(n.input[2])
        else:
            raise NotImplementedError(n.op_type)
        return y

    def write_back(self):
        """Return the model with the trained parameters and batch-norm statistics."""
        out = onnx.ModelProto()
        out.CopyFrom(self.model)
        bn_stats = {i for n in self.nodes if n.op_type == "BatchNormalization" for i in n.input[3:5]}
        for init in out.graph.initializer:
            k = self.key[init.name]
            if k in self.params or init.name in bn_stats:
                v = self.value(init.name).detach().cpu().numpy()
                dtype = numpy_helper.to_array(init).dtype
                init.CopyFrom(numpy_helper.from_array(v.astype(dtype), init.name))
        return out


def load(split):
    with open(f"{DATA}/{split}", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = torch.tensor(d[b"data"], dtype=torch.uint8).view(-1, 3, 32, 32)
    y = torch.tensor(d[b"fine_labels"], dtype=torch.long)
    return x, y


def norm(x):
    return (x.float() / 255.0 - MEAN.to(x.device)) / STD.to(x.device)


def augment(x):
    """Random crop with 4 pixels of zero padding and horizontal flip, on the device."""
    b = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=x.device)
    j = torch.randint(0, 9, (b,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (i[:, None] + ar[None, :])[:, None, :, None].expand(b, 3, 32, 40)
    xp = torch.gather(xp, 2, rows)
    cols = (j[:, None] + ar[None, :])[:, None, None, :].expand(b, 3, 32, 32)
    xp = torch.gather(xp, 3, cols)
    flip = torch.rand(b, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], xp.flip(3), xp)


@torch.no_grad()
def evaluate(net, x, y, bs=1000):
    net.eval()
    correct = 0
    for k in range(0, len(x), bs):
        correct += (net(norm(x[k:k + bs])).argmax(1) == y[k:k + bs]).sum().item()
    return correct / len(x) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pruned")
    ap.add_argument("dense")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--kd", type=float, default=0.5, help="weight of the distillation loss from the dense model")
    ap.add_argument("--temp", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"

    pruned = onnx.load(args.pruned)
    dense = onnx.load(args.dense)
    p_init = {i.name: numpy_helper.to_array(i) for i in pruned.graph.initializer}
    d_init = {i.name: numpy_helper.to_array(i) for i in dense.graph.initializer}
    masks = {}
    for n in pruned.graph.node:
        if n.op_type == "Quant" and n.input[0] in p_init and p_init[n.input[0]].ndim >= 2:
            w, wd = p_init[n.input[0]], d_init[n.input[0]]
            if ((w == 0) & (wd != 0)).any():  # every layer that was pruned (until 2026-12-22 only layers with more than half zeros, which dropped the masks of 1:2, 2:4 and lightly pruned channels)
                masks[n.input[0]] = (w != 0).astype(np.float32)
    print(f"{len(masks)} masked weights, density {np.mean([m.mean() for m in masks.values()]):.3f}", flush=True)

    xtr, ytr = load("train")
    xte, yte = load("test")
    xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)

    teacher = OnnxNet(dense).to(dev).eval()
    net = OnnxNet(pruned, masks).to(dev)
    log = {"args": vars(args), "dense_test": evaluate(teacher, xte, yte), "pruned_test": evaluate(net, xte, yte)}
    print(f"dense {log['dense_test']:.2f}%  pruned, not retrained {log['pruned_test']:.2f}%", flush=True)

    weights = [p for k, p in net.params.items() if p.ndim >= 2]
    others = [p for k, p in net.params.items() if p.ndim < 2]
    opt = torch.optim.SGD([{"params": weights, "weight_decay": args.wd}, {"params": others, "weight_decay": 0}],
                          lr=args.lr, momentum=0.9, nesterov=True)
    steps = args.epochs * math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    log["epochs"] = []
    t0 = time.time()
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        tot, n = 0.0, 0
        for k in range(0, len(xtr), args.bs):
            idx = perm[k:k + args.bs]
            xb = norm(augment(xtr[idx]))
            out = net(xb)
            loss = F.cross_entropy(out, ytr[idx])
            if args.kd > 0:
                with torch.no_grad():
                    tout = teacher(xb)
                kl = F.kl_div(F.log_softmax(out / args.temp, 1), F.softmax(tout / args.temp, 1), reduction="batchmean")
                loss = (1 - args.kd) * loss + args.kd * kl * args.temp**2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        acc = evaluate(net, xte, yte) if (ep + 1) % 5 == 0 or ep + 1 == args.epochs else None
        log["epochs"].append({"epoch": ep + 1, "loss": tot / n, "test": acc, "s": time.time() - t0})
        print(f"epoch {ep + 1}: loss {tot / n:.4f}" + (f", test {acc:.2f}%" if acc is not None else "")
              + f", {time.time() - t0:.0f}s", flush=True)

    out = net.write_back()
    onnx.save(out, args.out)
    o_init = {i.name: numpy_helper.to_array(i) for i in out.graph.initializer}
    back = sum(int(((o_init[k] != 0) & (w == 0) & (d_init[k] != 0)).sum()) for k, w in p_init.items() if w.ndim >= 2 and k in d_init and k in o_init)
    print(f"{back} pruned weights came back", flush=True)
    assert back == 0, "the training did not keep the zeros of the pruned model"
    # the written model, read back, must give what the trained network gives
    check = OnnxNet(onnx.load(args.out)).to(dev)
    log["final_test"] = evaluate(net, xte, yte)
    log["written_test"] = evaluate(check, xte, yte)
    print(f"final {log['final_test']:.2f}%, written model {log['written_test']:.2f}% -> {args.out}", flush=True)
    with open(args.out + ".json", "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
