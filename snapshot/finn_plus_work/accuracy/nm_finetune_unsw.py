"""Fine-tune a lane N:M pruned UNSW-NB15 MLP (FINN+ models/cybsec/unsw_nb15-mlp-w2a2.onnx) at the
level of its QONNX graph, as nm_finetune.py does for ResNet-18.

The model takes the 593 binarized features padded to 600 and ends in a BipolarQuant; it is trained
on the logit in front of the BipolarQuant with binary cross entropy and distillation from the dense
model's logit. Accuracy: sign of the output against the label of the test file.

usage: python nm_finetune_unsw.py PRUNED.onnx DENSE.onnx OUT.onnx [--epochs 20] [--lr 0.01]
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

sys.path.insert(0, "/mnt/data6/finn_plus_work/accuracy")
from nm_finetune import OnnxNet, ste  # noqa: E402

DATA = "/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz"


class UnswNet(OnnxNet):
    def compute(self, n, a, get):
        if n.op_type == "Div":
            return get(n.input[0]) / get(n.input[1])
        if n.op_type == "BipolarQuant":
            x, s = get(n.input[0]), get(n.input[1])
            return ste(x, lambda v: torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))) * s
        return super().compute(n, a, get)


def load(split):
    d = np.load(DATA)[split]
    # bipolar input as the FINN+ driver feeds it: the 0/1 features padded with 0 to 600, then 2x - 1
    x = np.zeros((len(d), 600), np.float32)
    x[:, :593] = d[:, :593]
    return torch.tensor(2 * x - 1), torch.tensor(d[:, 593].astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pruned")
    ap.add_argument("dense")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balanced", action="store_true", help="weight both classes equally (shares of the training file)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    pruned, dense = onnx.load(args.pruned), onnx.load(args.dense)
    p_init = {i.name: numpy_helper.to_array(i) for i in pruned.graph.initializer}
    d_init = {i.name: numpy_helper.to_array(i) for i in dense.graph.initializer}
    masks = {}
    for n in pruned.graph.node:
        if n.op_type == "Quant" and n.input[0] in p_init and p_init[n.input[0]].ndim >= 2:
            if not np.array_equal(p_init[n.input[0]], d_init[n.input[0]]):
                masks[n.input[0]] = (p_init[n.input[0]] != 0).astype(np.float32)
    print(f"{len(masks)} masked weights, density {[round(float(m.mean()), 3) for m in masks.values()]}", flush=True)
    logit = next(n.input[0] for n in dense.graph.node if n.op_type == "BipolarQuant")

    xtr, ytr = (t.to(dev) for t in load("train"))
    xte, yte = (t.to(dev) for t in load("test"))
    pos_weight = ((1 - ytr.mean()) / ytr.mean()).view(1) if args.balanced else None
    teacher = UnswNet(dense).to(dev).eval()
    net = UnswNet(pruned, masks).to(dev)

    @torch.no_grad()
    def evaluate(model):
        model.eval()
        out = torch.cat([model(xte[k:k + 8192]) for k in range(0, len(xte), 8192)]).view(-1)
        return ((out > 0).float() == yte).float().mean().item() * 100

    log = {"args": vars(args), "dense_test": evaluate(teacher), "pruned_test": evaluate(net)}
    print(f"dense {log['dense_test']:.2f}%  pruned, not retrained {log['pruned_test']:.2f}%", flush=True)

    weights = [p for p in net.params.values() if p.ndim >= 2]
    others = [p for p in net.params.values() if p.ndim < 2]
    opt = torch.optim.Adam([{"params": weights, "weight_decay": args.wd}, {"params": others, "weight_decay": 0}], lr=args.lr)
    steps = args.epochs * math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1, div_factor=10, final_div_factor=100)
    log["epochs"] = []
    t0 = time.time()
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        tot = 0.0
        for k in range(0, len(xtr), args.bs):
            idx = perm[k:k + args.bs]
            z = net(xtr[idx], keep=[logit])[logit].view(-1)
            loss = F.binary_cross_entropy_with_logits(z, ytr[idx], pos_weight=pos_weight)
            if args.kd > 0:
                with torch.no_grad():
                    tz = teacher(xtr[idx], keep=[logit])[logit].view(-1)
                loss = (1 - args.kd) * loss + args.kd * F.binary_cross_entropy_with_logits(z, torch.sigmoid(tz))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        acc = evaluate(net)
        log["epochs"].append({"epoch": ep + 1, "loss": tot / len(xtr), "test": acc, "s": time.time() - t0})
        print(f"epoch {ep + 1}: loss {tot / len(xtr):.4f}, test {acc:.2f}%, {time.time() - t0:.0f}s", flush=True)
    onnx.save(net.write_back(), args.out)
    check = UnswNet(onnx.load(args.out)).to(dev)
    log["final_test"], log["written_test"] = evaluate(net), evaluate(check)
    print(f"final {log['final_test']:.2f}%, written model {log['written_test']:.2f}% -> {args.out}", flush=True)
    json.dump(log, open(args.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
