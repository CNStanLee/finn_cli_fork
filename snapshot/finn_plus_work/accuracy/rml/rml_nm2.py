# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Accuracy of the RadioML 2018 transformer of finn-transformers (the model FINN+ ships, commit 3a21c22): the dense
model, the lane-aligned 1:4 pattern of the hardware build without retraining, and fine-tuning with the masks fixed
(or without masks, as the dense control of the same recipe).

Data: the evaluation split of finn-transformers (SNR >= -6 dB, 80/10/10 with seed 12), checked against the labels
in its classes.csv. The 1:4 masks are computed with lane_nm_mask on the integer weights, as for the hardware
model, and the pruned integer weights are checked against radioml_1of4_streamlined.onnx.

usage: python rml_nm2.py OUT_DIR [--prune 1:4|none] [--epochs 0] [--lr 5e-4] [--wd 0] [--kd 0.5] [--bs 512]
       [--freeze-act-scales] [--dropout P] [--srste LAMBDA] [--mask-freeze 0.75]

rml_nm2 (2026-12-08) adds to rml_nm.py:
  --dropout P   dropout of the encoder during fine-tuning (the shipped model is trained with 0.5)
  --srste L     dynamic lane-aligned masks (SR-STE, Zhou et al., ICLR 2021): the six sparse layers keep dense latent
                weights; every step the forward pass uses latent * mask, the mask is recomputed from |latent| (same
                lane-aligned N:M groups as the hardware), the gradient of the masked weight goes to all latent weights
                (straight-through) plus L * (1 - mask) * latent. The latent weights start from the dense model.
  --mask-freeze F  the mask stops changing after the fraction F of the training steps (fixed for the rest).

The shipped model was trained for 100 epochs with Adam (lr 1e-3, L2 weight decay 1e-5) and ReduceLROnPlateau,
ending at lr 3.1e-5; a peak lr of 5e-4 knocks the dense model from 71% to 66% (ft_dense).

--freeze-act-scales keeps the 15 learned activation scales (*.scaling_impl.value) of the shipped model. Trained, the
scale of the input quantizer of the positional add converges to exactly twice the scale of the embedding's ReLU
quantizer (ft_1of4: 2.03181171 * 255/256 = 2.023875), so a quarter of its inputs are exact half-integers. PyTorch
rounds them half to even, the thresholds of onnx-passes (x >= k + 0.5) round them up, and the streamlined model
differs from the trained one (23 of 300 argmax flips; onnx-passes verification fails).
"""
import argparse
import json
import math
import os
import sys
import time

sys.path[:0] = ["/mnt/data6/finn_plus_work/envs/fxt_extra", "/mnt/data6/finn_plus_work/finn-transformers",
                "/mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff"]
os.chdir("/mnt/data6/finn_plus_work/finn-transformers")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from onnx import numpy_helper  # noqa: E402

from lane_nm import check_lane_nm, lane_nm_mask  # noqa: E402
from radioml.dataset import get_datasets  # noqa: E402
from radioml.model import Model  # noqa: E402

DATA = "/mnt/data6/datasets/radioml/GOLD_XYZ_OSC.0001_1024.hdf5"
SHIPPED = "/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml"
PRUNED_ONNX = "/mnt/data6/finn_plus_work/pareto/rml/radioml_1of4_streamlined.onnx"
# PyTorch layer -> (MatMul of the streamlined graph, lane stride of the 1:4 pattern), from map_layers.py
SPARSE = {"enc.1.mha.q_projection": ("MatMul_1", 12), "enc.1.mha.k_projection": ("MatMul_2", 12),
          "enc.1.mha.v_projection": ("MatMul_3", 12), "enc.1.mha.o_projection": ("MatMul_10", 12),
          "enc.2.mlp.4": ("MatMul_11", 12), "enc.2.mlp.8": ("MatMul_12", 48)}


def load_splits(splits):
    """Rows of X for several splits [(dataset, dtype)], each in the order of its split, in one sequential pass
    over the file (point selection of h5py is slow for hundreds of thousands of scattered rows)."""
    outs, where = [], []
    for ds, dtype in splits:
        idx = np.asarray(ds.indices)
        outs.append(np.empty((len(idx), 1024, 2), dtype))
        where.append((idx, np.argsort(idx), np.sort(idx)))
    with h5py.File(DATA, "r") as f:
        X = f["X"]
        block = 131072
        for lo in range(0, X.shape[0], block):
            hi = min(lo + block, X.shape[0])
            xb = None
            for out, (idx, order, srt) in zip(outs, where):
                a, b = np.searchsorted(srt, [lo, hi])
                if a == b:
                    continue
                if xb is None:
                    xb = X[lo:hi]
                out[order[a:b]] = xb[srt[a:b] - lo].astype(out.dtype)
    res = []
    for (ds, _), out, (idx, _, _) in zip(splits, outs, where):
        res.append((torch.from_numpy(out).view(len(idx), 1, 1024, 2), torch.from_numpy(ds.cls[idx].astype(np.int64)),
                    torch.from_numpy(ds.snr[idx].astype(np.int64))))
    return res


def int_weight(m):
    qw = m.quant_weight()
    return (qw.value / qw.scale).detach().round().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--prune", default="1:4")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--freeze-act-scales", action="store_true")
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--srste", type=float, default=None)
    ap.add_argument("--mask-freeze", type=float, default=0.75)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(12)
    # full fp32: with TF32 (cuDNN default) the 4-bit model flips quantisation levels on the GPU
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    np.random.seed(12)
    dev = "cuda"
    params = yaml.safe_load(open("radioml/params.yaml"))
    if args.dropout is not None:
        params["model"]["dropout"] = args.dropout
    t0 = time.time()
    train_ds, valid_ds, eval_ds = get_datasets(path=DATA, **params["dataset"])
    print(f"splits {len(train_ds)} / {len(valid_ds)} / {len(eval_ds)}", flush=True)
    loads = [(eval_ds, np.float32)] + ([(train_ds, np.float16), (valid_ds, np.float16)] if args.epochs else [])
    loaded = load_splits(loads)
    xe, ye, se = loaded[0]
    shipped = np.loadtxt(f"{SHIPPED}/classes.csv", delimiter=",", skiprows=1, dtype=np.int64)
    assert np.array_equal(shipped[:, 0], ye.numpy()), "evaluation split differs from finn-transformers"
    print(f"evaluation split matches classes.csv ({len(ye)} samples), {time.time() - t0:.0f}s", flush=True)

    def new_model():
        m = Model(**params["model"])
        m.load_state_dict(torch.load(f"{SHIPPED}/model.pt", map_location="cpu"))
        return m.to(dev)

    @torch.no_grad()
    def evaluate(m, x, y, s=None):
        m.eval()
        pred = torch.cat([m(x[k:k + 4096].to(dev).float()).argmax(-1).cpu() for k in range(0, len(x), 4096)])
        acc = (pred == y).float().mean().item() * 100
        per_snr = {int(v): round((pred[s == v] == y[s == v]).float().mean().item() * 100, 2)
                   for v in s.unique()} if s is not None else None
        return acc, pred, per_snr

    teacher = new_model().eval()
    acc_dense, pred_dense, snr_dense = evaluate(teacher, xe, ye, se)
    agree = float((pred_dense.numpy() == shipped[:, 1]).mean())
    print(f"dense {acc_dense:.2f}% (shipped accuracy.yaml 70.76%), predictions equal to classes.csv: {agree:.4f}",
          flush=True)
    log = {"args": vars(args), "dense_eval": acc_dense, "dense_per_snr": snr_dense, "agree_shipped": agree}

    net = new_model()
    layers = dict(net.named_modules())
    masks = {}
    if args.prune != "none":
        n, mm = (int(v) for v in args.prune.split(":"))
        g = onnx.load(PRUNED_ONNX).graph
        init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        mm_w = {nd.name: init[nd.input[1]] for nd in g.node if nd.op_type == "MatMul" and nd.input[1] in init}
        nm = (n, mm)
        latent = {}
        for name, (matmul, stride) in SPARSE.items():
            mod = layers[name]
            if args.srste is not None:
                latent[name] = torch.nn.Parameter(mod.weight.detach().clone())
            w0, s0 = int_weight(mod), mod.quant_weight().scale.detach()
            keep = lane_nm_mask(w0, n, mm, stride)
            masks[name] = torch.tensor(keep, dtype=torch.float32, device=dev)
            with torch.no_grad():
                # kept weights on their integer grid points with the original scale: the per-tensor scale is derived
                # from the largest float weight, which pruning may remove when 4-bit integers tie (enc.1.mha.v);
                # this way the scale stays and the integers equal the hardware model
                mod.weight.copy_(torch.tensor(w0 * keep, dtype=torch.float32, device=dev) * s0.to(dev))
            if (n, mm) == (1, 4):
                assert np.array_equal(int_weight(mod), mm_w[matmul].T), f"{name}: differs from {matmul} of the hardware model"
        print("masks set" + (", integer weights equal to the 1:4 hardware model" if args.prune == "1:4" else ""), flush=True)
    acc0, _, snr0 = evaluate(net, xe, ye, se)
    print(f"{args.prune} before fine-tuning {acc0:.2f}%", flush=True)
    log.update(pruned_eval=acc0, pruned_per_snr=snr0)

    if args.epochs:
        (xt, yt, _), (xv, yv, _) = loaded[1], loaded[2]
        xt, yt = xt.to(dev), yt.to(dev)
        loaded[1] = None  # free the host copy of the training split
        print(f"training data on the GPU, {time.time() - t0:.0f}s", flush=True)
        if args.freeze_act_scales:
            frozen = [n for n, p in net.named_parameters() if n.endswith("scaling_impl.value")]
            for n, p in net.named_parameters():
                p.requires_grad_(n not in frozen)
            print(f"{len(frozen)} activation scales frozen", flush=True)
        srste = args.srste is not None and bool(masks)
        sparse_w = {id(layers[name].weight) for name in masks} if srste else set()
        train_p = [p for p in net.parameters() if p.requires_grad and id(p) not in sparse_w]
        if srste:
            train_p += list(latent.values())
        opt = torch.optim.Adam(train_p, lr=args.lr, weight_decay=args.wd)
        steps = args.epochs * math.ceil(len(xt) / args.bs)
        freeze_step = int(args.mask_freeze * steps)
        step = 0
        flips = 0

        def load_masked():
            with torch.no_grad():
                for name, mk in masks.items():
                    layers[name].weight.copy_(latent[name] * mk)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1, div_factor=10,
                                                    final_div_factor=100)
        log["epochs"] = []
        t1 = time.time()
        for ep in range(args.epochs):
            net.train()
            perm = torch.randperm(len(xt), device=dev)
            tot = 0.0
            for k in range(0, len(xt), args.bs):
                i = perm[k:k + args.bs]
                x, y = xt[i].float(), yt[i]
                if srste:
                    if step < freeze_step:
                        for name, (matmul, stride) in SPARSE.items():
                            new = lane_nm_mask(latent[name].detach(), nm[0], nm[1], stride).float()
                            flips += int((new != masks[name]).sum().item()) if step % 500 == 0 else 0
                            masks[name] = new
                    load_masked()
                step += 1
                z = net(x)
                loss = F.cross_entropy(z, y)
                if args.kd > 0:
                    with torch.no_grad():
                        tz = teacher(x)
                    loss = (1 - args.kd) * loss + args.kd * F.cross_entropy(z, F.softmax(tz, -1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if srste:
                    for name, mk in masks.items():
                        w = layers[name].weight
                        latent[name].grad = w.grad + args.srste * (1 - mk) * latent[name].detach()
                        w.grad = None
                opt.step()
                sched.step()
                if masks and not srste:
                    with torch.no_grad():
                        for name, mk in masks.items():
                            layers[name].weight.mul_(mk)
                tot += loss.item() * len(i)
            if srste:
                load_masked()
            va, _, _ = evaluate(net, xv, yv)
            log["epochs"].append({"epoch": ep + 1, "loss": tot / len(xt), "valid": va, "s": round(time.time() - t1),
                                  "mask_flips_sampled": flips})
            print(f"epoch {ep + 1}: loss {tot / len(xt):.4f}, valid {va:.2f}%, {time.time() - t1:.0f}s"
                  + (f", mask flips (sampled) {flips}{' (frozen)' if step >= freeze_step else ''}" if srste else ""), flush=True)
            flips = 0
            torch.save(net.state_dict(), f"{args.out}/model.pt")
        acc1, _, snr1 = evaluate(net, xe, ye, se)
        if masks:
            for name, (matmul, stride) in SPARSE.items():
                w = int_weight(layers[name])
                assert np.all(w[masks[name].cpu().numpy() == 0] == 0), f"{name}: pruned weights are not zero"
                chk = check_lane_nm(w, nm[0], nm[1], stride)
                assert chk["ok"], f"{name}: not lane {args.prune}: {chk}"
        print(f"fine-tuned {acc1:.2f}% (dense {acc_dense:.2f}%)", flush=True)
        log.update(finetuned_eval=acc1, finetuned_per_snr=snr1)
    json.dump(log, open(f"{args.out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
