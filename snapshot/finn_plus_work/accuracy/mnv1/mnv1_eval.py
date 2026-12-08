# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Top-1/top-5 accuracy of the FINN MobileNet-V1 w4a4 graphs (dense and lane-aligned 1:4) on the ImageNet
validation split, executed on the GPU by a torch interpreter of the FINN-ONNX graph (Div/Sub/Mul/Add, Conv,
BatchNormalization, MultiThreshold, QuantAvgPool2d, Reshape, MatMul, TopK). The interpreter is checked against
qonnx execution on real images first. Preprocessing as FINN's tests: RGB, smaller side resized to 256, centre
crop 224, values 0..255 in NCHW (the graph normalises).

usage: python mnv1_eval.py MODEL.onnx [MODEL.onnx ...] --val DIR_OF_PARQUET [--n 50000] [--check 4]
"""
import argparse
import glob
import io
import json
import sys
import time

import numpy as np
import onnx
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from onnx import numpy_helper
from PIL import Image


class FinnGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.g = model.graph
        self.init = {i.name: torch.tensor(numpy_helper.to_array(i).copy()) for i in self.g.initializer}
        self.attrs = [{a.name: onnx.helper.get_attribute_value(a) for a in n.attribute} for n in self.g.node]

    def to(self, dev):
        self.init = {k: v.to(dev) for k, v in self.init.items()}
        return self

    @torch.no_grad()
    def forward(self, x, keep=()):
        env = dict(self.init)
        env[self.g.input[0].name] = x
        for n, a in zip(self.g.node, self.attrs):
            i = [env[k] if k else None for k in n.input]
            t = n.op_type
            if t == "Div":
                y = i[0] / i[1]
            elif t == "Sub":
                y = i[0] - i[1]
            elif t == "Mul":
                y = i[0] * i[1]
            elif t == "Add":
                y = i[0] + i[1]
            elif t == "Conv":
                p = a.get("pads", [0, 0, 0, 0])
                y = F.conv2d(F.pad(i[0], (p[1], p[3], p[0], p[2])), i[1], i[2] if len(i) > 2 else None,
                             a.get("strides", [1, 1]), 0, a.get("dilations", [1, 1]), a.get("group", 1))
            elif t == "BatchNormalization":
                y = F.batch_norm(i[0], i[3], i[4], i[1], i[2], False, 0.0, a.get("epsilon", 1e-5))
            elif t == "MultiThreshold":
                thr = i[1]  # (C, T)
                v = i[0].movedim(1, -1).unsqueeze(-1)  # N H W C 1
                y = (v >= thr).sum(-1).to(v.dtype).movedim(-1, 1)
                y = y * a.get("out_scale", 1.0) + a.get("out_bias", 0.0)
            elif t == "QuantAvgPool2d":
                k, s = a["kernel"], a["stride"]
                acc = (2 ** a["ibits"] - 1) * k * k
                shift = max(int(acc).bit_length() - a["obits"], 0)
                y = torch.round(F.avg_pool2d(i[0], k, s) * (k * k))
                y = torch.floor(y / 2 ** shift)
            elif t == "Reshape":
                y = i[0].reshape([x.shape[0]] + [int(d) for d in i[1].tolist()[1:]])
            elif t == "MatMul":
                y = i[0] @ i[1]
            elif t == "TopK":
                y = torch.topk(i[0], int(i[1].flatten()[0].item()), dim=a.get("axis", -1))
                env[n.output[0]], env[n.output[1]] = y.values, y.indices.to(torch.float32)
                continue
            else:
                raise NotImplementedError(t)
            env[n.output[0]] = y
        out = env[self.g.output[0].name]
        return (out, {k: env[k] for k in keep}) if keep else out


def preprocess(jpeg_bytes):
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    img = TF.center_crop(TF.resize(img, 256), 224)
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1).copy()


def val_batches(val_dir, n, bs):
    import pyarrow.parquet as pq

    done = 0
    for f in sorted(glob.glob(f"{val_dir}/validation-*.parquet")):
        t = pq.read_table(f)
        imgs, labels = t.column("image").to_pylist(), t.column("label").to_pylist()
        for k in range(0, len(labels), bs):
            take = min(bs, n - done)
            if take <= 0:
                return
            yield np.stack([preprocess(d["bytes"]) for d in imgs[k:k + take]]), np.asarray(labels[k:k + take])
            done += take


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--val", required=True)
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--check", type=int, default=4)
    args = ap.parse_args()
    dev = "cuda"
    nets = {m: FinnGraph(onnx.load(m)).to(dev) for m in args.models}
    if args.check:
        from qonnx.core.modelwrapper import ModelWrapper
        from qonnx.core.onnx_exec import execute_onnx
        x, _ = next(val_batches(args.val, args.check, args.check))
        for m, net in nets.items():
            mw = ModelWrapper(m)
            scores = [n for n in mw.graph.node if n.op_type == "TopK"][0].input[0]
            for j in range(args.check):
                ref = execute_onnx(mw, {mw.graph.input[0].name: x[j:j + 1]}, return_full_exec_context=True)[scores]
                got = net(torch.tensor(x[j:j + 1], device=dev), keep=[scores])[1][scores].cpu().numpy()
                # compare the class scores: the order of tied scores in the top 5 may differ
                assert np.allclose(ref, got, rtol=1e-5, atol=1e-4), f"{m}: interpreter differs from qonnx on image {j}"
        print(f"interpreter equals qonnx execution on {args.check} images for {len(nets)} models", flush=True)
    if args.n == 0:
        return {"checked": args.check}
    hits = {m: [0, 0] for m in args.models}
    total, t0 = 0, time.time()
    for x, y in val_batches(args.val, args.n, args.bs):
        xt = torch.tensor(x, device=dev)
        for m, net in nets.items():
            top5 = net(xt).long().cpu().numpy()
            hits[m][0] += int((top5[:, 0] == y).sum())
            hits[m][1] += int((top5 == y[:, None]).any(1).sum())
        total += len(y)
        if total % 5000 < args.bs:
            print(f"{total} images, " + ", ".join(f"{m.split('/')[-1]} {100 * h[0] / total:.2f}%" for m, h in hits.items())
                  + f", {time.time() - t0:.0f}s", flush=True)
    res = {m: {"top1": 100 * h[0] / total, "top5": 100 * h[1] / total, "images": total} for m, h in hits.items()}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
