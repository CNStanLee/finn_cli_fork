# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Dense baseline of train_mx.py (2026-12-21, --dense-net): every weight of the convolutions and of the dense layers has
the same --dense-bits format and no mask is applied, the activations are trained as in the mixed network.

Mixed training of LeNet-5 for the two-mode design (2026-12-21): the two convolutions as in train_hgq2.py (HGQ,
per-weight bit widths, their cost counted --conv-weight times, unrolled into adder graphs in hardware), the three
dense layers with one fixed weight format per layer and a lane-aligned N:M mask (folded into the sparse MVU).

The dense layers train freely for the first --prune-at epochs; then a lane N:M mask is taken from the magnitudes
(finn.util.lane_nm, the stride the sparse MVU can fold with at --dense-bits) and applied after every step.
Their activations keep one format per layer (a folded layer has one threshold set per layer).

usage: train_mx.py NAME [--epochs N] [--n 1 --m 4] [--dense-bits 4] [--dense-int 0] [--conv-weight 50]
                        [--beta-start B] [--beta-end B] [--prune-at E] [--seed S] [--threads T]
"""
import argparse
import json
import os
import sys

os.environ["KERAS_BACKEND"] = "torch"
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import keras  # noqa: E402
from hgq.config import LayerConfigScope, QuantizerConfig, QuantizerConfigScope  # noqa: E402
from hgq.constraints import MinMax  # noqa: E402
from hgq.layers import QConv2D, QDense, QMaxPool2D  # noqa: E402
from hgq.utils.sugar import BetaScheduler, FreeEBOPs, ParetoFront, PieceWiseSchedule  # noqa: E402
import importlib.util  # noqa: E402

# lane_nm.py from the branch that has it, loaded as a file so that it does not shadow the installed finn
_spec = importlib.util.spec_from_file_location("lane_nm", "/mnt/data6/finn_plus_work/worktrees/hgq-import/src/finn/util/lane_nm.py")
_lane = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lane)
check_lane_nm, default_stride, lane_nm_mask = _lane.check_lane_nm, _lane.default_stride, _lane.lane_nm_mask

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--epochs", type=int, default=1500)
p.add_argument("--n", type=int, default=1)
p.add_argument("--m", type=int, default=4)
p.add_argument("--dense-bits", type=int, default=4, help="bits of every dense weight, sign included")
p.add_argument("--dense-int", type=int, default=0, help="integer bits of the dense weights (sign excluded)")
p.add_argument("--conv-weight", type=int, default=50)
p.add_argument("--beta-start", type=float, default=1e-8)
p.add_argument("--beta-end", type=float, default=2e-6)
p.add_argument("--prune-at", type=int, default=0, help="epoch of the mask (default: a tenth of the epochs)")
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--dense-net", action="store_true")
a = p.parse_args()
torch.set_num_threads(a.threads)
keras.utils.set_random_seed(a.seed)
prune_at = a.prune_at or max(1, a.epochs // 10)

# the same split as train_hgq2.py
d = np.load("/mnt/data6/finn_plus_work/hgq/data/mnist.npz")
i = np.random.default_rng(0).permutation(len(d["xtr"]))
x, y = (d["xtr"][i].astype(np.float32) / 256.0)[..., None], d["ytr"][i].astype(np.int64)
nv = len(x) // 10
xtr, ytr, xva, yva = x[:-nv], y[:-nv], x[-nv:], y[-nv:]

# one fixed format per dense layer: dense_bits bits with the sign, dense_int integer bits
dense_kq = QuantizerConfig("kbi", "weight", k0=True, b0=a.dense_bits - 1, i0=a.dense_int, trainable=False,
                           homogeneous_axis=(0, 1))
conv_kw = dict(kq_conf=QuantizerConfig("kbi", "weight", k0=True, b0=a.dense_bits - 1, i0=a.dense_int, trainable=False,
                                       homogeneous_axis=(0, 1, 2, 3))) if a.dense_net else {}
if a.dense_net:
    a.n = a.m
with (
    QuantizerConfigScope(place="all", default_q_type="kbi", overflow_mode="SAT_SYM"),
    QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP"),
    LayerConfigScope(enable_ebops=True, beta0=1e-6),
):
    # dense network: one activation format per layer as in FINN, so that the exported integer weights keep --dense-bits
    with QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP", homogeneous_axis=(0, 1, 2, 3) if a.dense_net else (0, 1, 2)):
        conv = [
            keras.layers.Input((28, 28, 1)),
            QConv2D(6, 5, padding="same", activation="relu", parallelization_factor=a.conv_weight, **conv_kw,
                    iq_conf=QuantizerConfig("kif", "datalane", k0=False, i0=1, f0=4, fc=MinMax(0, 8), overflow_mode="WRAP", homogeneous_axis=(0, 1, 2))),
            QMaxPool2D(2),
            QConv2D(16, 5, activation="relu", parallelization_factor=a.conv_weight, **conv_kw), QMaxPool2D(2),
        ]
    with QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP", homogeneous_axis=(0, 1)):
        dense = [QDense(120, activation="relu", kq_conf=dense_kq, name="fc1"),
                 QDense(84, activation="relu", kq_conf=dense_kq, name="fc2"),
                 QDense(10, kq_conf=dense_kq, name="fc3")]
    model = keras.Sequential(conv + [keras.layers.Flatten()] + dense)

out = f"/mnt/data6/finn_plus_work/hgq/runs/{a.name}"
os.makedirs(out, exist_ok=True)
batch = 1024
steps = int(np.ceil(len(xtr) / batch))
model.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(a.lr, a.epochs * steps)),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])

masks = {}
strides = {}


class LaneNM(keras.callbacks.Callback):
    """Take the lane N:M masks of the dense layers at epoch prune_at, then keep them after every step."""

    def on_epoch_begin(self, epoch, logs=None):
        if epoch == prune_at and not masks:
            for layer in dense:
                k = keras.ops.convert_to_numpy(layer.kernel)  # (in, out)
                s = default_stride(k.shape[0], a.m, a.dense_bits)
                strides[layer.name] = s
                masks[layer.name] = torch.as_tensor(lane_nm_mask(k.T, a.n, a.m, s).T, dtype=torch.float32,
                                                    device=layer.kernel.value.device)
            print(f"lane {a.n}:{a.m} masks at epoch {epoch}, strides {strides}", flush=True)
            self.apply()

    def apply(self):
        with torch.no_grad():
            for layer in dense:
                layer.kernel.value.mul_(masks[layer.name])

    def on_train_batch_end(self, batch, logs=None):
        if masks:
            self.apply()


beta = BetaScheduler(PieceWiseSchedule([(0, a.beta_start, "constant"), (a.epochs // 20, a.beta_start, "log"), (a.epochs, a.beta_end, "constant")]))
# only models with the masks in place are kept
pareto = ParetoFront(out, ["val_accuracy", "ebops"], [1, -1], fname_format="ep{epoch}-acc{val_accuracy:.4f}-ebops{ebops:.0f}.keras",
                     enable_if=lambda logs: bool(masks) and logs.get("val_accuracy", 0) > 0.97)


class Progress(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if epoch % max(1, a.epochs // 40) == 0 or epoch == a.epochs - 1:
            print(f"ep {epoch} loss {logs['loss']:.4f} acc {logs['accuracy']:.4f} val_acc {logs['val_accuracy']:.4f} ebops {logs['ebops']:.0f}", flush=True)


lane = LaneNM()
hist = model.fit(xtr, ytr, batch_size=batch, epochs=a.epochs, validation_data=(xva, yva), verbose=0,
                 callbacks=[FreeEBOPs(), beta, lane, pareto, Progress()])
for layer in dense:
    r = check_lane_nm(keras.ops.convert_to_numpy(layer.kernel).T, a.n, a.m, strides[layer.name])
    print(layer.name, "stride", strides[layer.name], {k: v for k, v in r.items() if not isinstance(v, (list, np.ndarray))})
h = hist.history
json.dump({k: [float(v) for v in vs] for k, vs in h.items()}, open(f"{out}/history.json", "w"))
json.dump({"args": vars(a), "strides": strides}, open(f"{out}/mx.json", "w"))
print(a.name, "epochs", a.epochs, "final val_acc", round(h["val_accuracy"][-1], 4), "ebops", round(h["ebops"][-1]),
      "saved", len([f for f in os.listdir(out) if f.endswith(".keras")]))
