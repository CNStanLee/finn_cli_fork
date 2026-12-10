# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Stimulus and reference for the U55C board runs of the two ResNet-18 (W3A3, CIFAR-100) designs.

usage: gen_ref.py <build name, e.g. r18_1of4_ft> <QONNX model of the accuracy evaluation or -> [N]
Writes to ../data/:
  cifar100_test_u8.bin         10000 x 3 x 32 x 32 uint8, the CIFAR-100 test set as stored (NCHW), common to all designs
  cifar100_test_labels.bin     10000 uint8 fine labels
  cifar100_test_nhwc_f32.sha256  SHA-256 of the float32 NHWC stream that host.py builds from the uint8 file
  <build>_expected_f32.bin     N x 100 float32: output of the build's step_resnet_streamline.onnx (the integer network
                               with the final Mul / Add), executed in Python on the same inputs, one image at a time
  <build>_ref.txt              top-1 of the reference, agreement with the QONNX source model
The hardware partition starts after the Transpose NCHW -> NHWC of dataflow_parent.onnx, so the stream is the
normalised float32 image in NHWC order, one float per 32-bit beat, little endian.
"""
import os, sys, time, pickle, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.infer_shapes import InferShapes

DATA = "/mnt/data6/archive/prj_bk1/SNOWS/CNN_pruning/datasets/cifar-100-python/test"
OUT = "/mnt/data6/finn_plus_work/board_power/u55c/data/"
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.2470, 0.2435, 0.2616], np.float32).reshape(1, 3, 1, 1)

build, qonnx_path = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
bs = 250
with open(DATA, "rb") as f:
    d = pickle.load(f, encoding="bytes")
u8 = np.ascontiguousarray(d[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8))
y = np.array(d[b"fine_labels"], np.uint8)
x = (u8.astype(np.float32) / np.float32(255.0) - MEAN) / STD          # same expression as accuracy/eval_r18.py
assert x.dtype == np.float32
nhwc = np.ascontiguousarray(x.transpose(0, 2, 3, 1)).astype("<f4")
u8.tofile(OUT + "cifar100_test_u8.bin"); y.tofile(OUT + "cifar100_test_labels.bin")
open(OUT + "cifar100_test_nhwc_f32.sha256", "w").write(hashlib.sha256(nhwc.tobytes()).hexdigest() + "\n")


def batched(path):
    m = ModelWrapper(path)
    m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = bs
    m.graph.output[0].type.tensor_type.shape.dim[0].dim_value = bs
    del m.graph.value_info[:]
    for node in m.graph.node:
        if node.op_type == "Reshape":
            s = m.get_initializer(node.input[1])
            if s is not None and s[0] == 1:
                s = s.copy(); s[0] = bs
                m.set_initializer(node.input[1], s)
    return m.transform(InferShapes())


def run(m, xs):
    iname, oname = m.graph.input[0].name, m.graph.output[0].name
    outs = []
    for i in range(0, len(xs), bs):
        xb = xs[i:i + bs]
        k = len(xb)
        if k < bs:
            xb = np.concatenate([xb, np.zeros((bs - k,) + xb.shape[1:], np.float32)])
        outs.append(execute_onnx(m, {iname: xb})[oname][:k].astype(np.float32))
        print(f"  {i + k} images, {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(outs)


t0 = time.time()
sl_path = f"/mnt/data6/finn_plus_work/paper_builds/{build}/output/intermediate_models/step_resnet_streamline.onnx"


def _init():
    global _m, _i, _o
    _m = ModelWrapper(sl_path); _i = _m.graph.input[0].name; _o = _m.graph.output[0].name


def _one(k):
    return k, execute_onnx(_m, {_i: x[k:k + 1]})[_o][0].astype(np.float32)


if __name__ == "__main__":
    # the streamlined model (Im2Col / MultiThreshold) does not take a batch: one image per execution, in parallel
    import multiprocessing as mp
    workers = int(os.environ.get("WORKERS", "4"))
    ref = np.zeros((n, 100), np.float32)
    with mp.Pool(workers, initializer=_init) as pool:
        for c, (k, r) in enumerate(pool.imap_unordered(_one, range(n), chunksize=20)):
            ref[k] = r
            if (c + 1) % 500 == 0:
                print(f"  {c + 1} images, {time.time() - t0:.0f}s", flush=True)
    ref.astype("<f4").tofile(OUT + f"{build}_expected_f32.bin")
    lines = [f"build {build}: reference = {sl_path}, one image per execution",
             f"images {n}",
             f"top-1 of the reference on the {n} images: {(ref.argmax(1) == y[:n]).mean() * 100:.2f} %"]
    if qonnx_path != "-":
        q = run(batched(qonnx_path), x[:n])
        lines += [f"QONNX source model {qonnx_path}: top-1 {(q.argmax(1) == y[:n]).mean() * 100:.2f} %",
                  f"reference vs QONNX: argmax differs on {(q.argmax(1) != ref.argmax(1)).sum()} of {n} images; "
                  f"max |logit difference| {np.abs(q - ref).max():.3g}; bit-identical rows {(q == ref).all(1).sum()}"]
    open(OUT + f"{build}_ref.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
