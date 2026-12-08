# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fine-tune the Brevitas MobileNet-V1 4-bit model (pretrained release, the model of FINN's MobileNet-V1 graph) with
the lane-aligned 1:4 pattern of the hardware build fixed (or without masks, as the dense control), on a subset of the
ImageNet training split, with distillation from the dense model; evaluate on the validation split.

Masks: lane_nm_mask on the integer weights with the strides of layers_mobilenetv1_imagenet.json (the rule used for the
hardware model; the Brevitas integers differ from the FINN graph in at most 4 elements by one step per layer). Kept
weights are put on their integer grid points with the original per-channel scales.

usage: python mnv1_nm.py OUT_DIR --train DIR --val DIR [--prune 1:4|none] [--epochs 10] [--lr 1e-4] [--kd 0.5]
       [--train-shards 40] [--bs 128] [--workers 10]
"""
import argparse
import glob
import io
import json
import math
import os
import sys
import time

os.environ.setdefault("TORCH_HOME", "/mnt/data6/finn_plus_work/accuracy/mnv1/torch_home")
sys.path.insert(0, "/mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff")
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from brevitas_examples.imagenet_classification.models import model_with_cfg  # noqa: E402
from PIL import Image  # noqa: E402

from lane_nm import lane_nm_mask  # noqa: E402

WEIGHTS = "/mnt/data6/finn_plus_work/accuracy/mnv1/quant_mobilenet_v1_4b-0100a667.pth"
CFG = "/mnt/data6/prj/finn_cli_fork/dev_notes/nm_handoff/layers_mobilenetv1_imagenet.json"
MEAN, STD = [0.485, 0.456, 0.406], [0.226, 0.226, 0.226]


class Parquet(torch.utils.data.Dataset):
    def __init__(self, files, tf):
        self.rows = []
        for f in files:
            t = pq.read_table(f, columns=["image", "label"])
            self.rows += list(zip((d["bytes"] for d in t.column("image").to_pylist()), t.column("label").to_pylist()))
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        b, y = self.rows[i]
        return self.tf(Image.open(io.BytesIO(b)).convert("RGB")), y


def new_model(dev):
    m, _ = model_with_cfg("quant_mobilenet_v1_4b", pretrained=None)
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return m.to(dev)


def int_weight(m):
    qw = m.quant_weight()
    return (qw.value / qw.scale).detach().round(), qw.scale.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--prune", default="1:4")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--train-shards", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    norm = T.Normalize(MEAN, STD)
    val_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])
    train_tf = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    val = torch.utils.data.DataLoader(Parquet(sorted(glob.glob(f"{args.val}/validation-*.parquet")), val_tf),
                                      batch_size=256, num_workers=args.workers)

    @torch.no_grad()
    def evaluate(m):
        m.eval()
        top1 = top5 = n = 0
        for x, y in val:
            p = m(x.to(dev)).topk(5, -1).indices.cpu()
            top1 += int((p[:, 0] == y).sum())
            top5 += int((p == y[:, None]).any(1).sum())
            n += len(y)
        return 100 * top1 / n, 100 * top5 / n

    teacher = new_model(dev).eval()
    log = {"args": vars(args)}
    log["dense_top1"], log["dense_top5"] = evaluate(teacher)
    print(f"dense {log['dense_top1']:.2f}% / {log['dense_top5']:.2f}%", flush=True)
    net = new_model(dev)
    mods = [m for _, m in net.named_modules() if hasattr(m, "quant_weight") and getattr(m, "weight", None) is not None]
    cfg = json.load(open(CFG))["layers"]
    assert len(mods) == len(cfg)
    masks = {}
    if args.prune != "none":
        n, mm = (int(v) for v in args.prune.split(":"))
        for mod, c in zip(mods, cfg):
            if not c["sparse"]:
                continue
            w0, s0 = int_weight(mod)
            keep = torch.tensor(lane_nm_mask(w0.cpu().numpy(), n, mm, c["stride"][f"M={mm}"]), dtype=torch.float32,
                                device=dev)
            masks[mod] = keep
            with torch.no_grad():
                mod.weight.copy_(w0 * keep * s0)
    log["pruned_top1"], log["pruned_top5"] = evaluate(net)
    print(f"{args.prune} before fine-tuning {log['pruned_top1']:.2f}% / {log['pruned_top5']:.2f}%", flush=True)
    if args.epochs:
        files = sorted(glob.glob(f"{args.train}/train-*.parquet"))[:args.train_shards]
        train = torch.utils.data.DataLoader(Parquet(files, train_tf), batch_size=args.bs, shuffle=True,
                                            num_workers=args.workers, drop_last=True, persistent_workers=True)
        print(f"{len(train.dataset)} training images from {len(files)} shards", flush=True)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
        steps = args.epochs * len(train)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1, div_factor=10,
                                                    final_div_factor=100)
        log["epochs"] = []
        t0 = time.time()
        for ep in range(args.epochs):
            net.train()
            tot = 0.0
            for x, y in train:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                z = net(x)
                loss = F.cross_entropy(z, y)
                if args.kd > 0:
                    with torch.no_grad():
                        tz = teacher(x)
                    loss = (1 - args.kd) * loss + args.kd * F.cross_entropy(z, F.softmax(tz, -1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    for mod, mk in masks.items():
                        mod.weight.mul_(mk)
                tot += loss.item() * len(y)
            t1, t5 = evaluate(net)
            log["epochs"].append({"epoch": ep + 1, "loss": tot / len(train.dataset), "top1": t1, "top5": t5,
                                  "s": round(time.time() - t0)})
            print(f"epoch {ep + 1}: loss {tot / len(train.dataset):.4f}, val {t1:.2f}% / {t5:.2f}%, "
                  f"{time.time() - t0:.0f}s", flush=True)
            torch.save(net.state_dict(), f"{args.out}/model.pt")
        log["finetuned_top1"], log["finetuned_top5"] = log["epochs"][-1]["top1"], log["epochs"][-1]["top5"]
    json.dump(log, open(f"{args.out}/log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
