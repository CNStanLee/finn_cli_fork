"""HGQ training of the other small networks, as the front end of the fully unrolled strategy.

usage: train_hgq2.py NAME --data unsw|mnist [--epochs N] [--beta-end B] [--threads T] [--bn] [--hidden 64,64,64]
                          [--batch N] [--lr X] [--dropout P] [--seed S]

unsw:  UNSW-NB15 as binarised by FINN's cybersecurity example (593 one-bit inputs, one output). Validation is a
       random tenth of the training file; the test file is not used for anything in here. With --balanced the
       two classes count equally (the training file has 68% attacks, the test file 55%).
mnist: LeNet-5 (two 5x5 convolutions with 2x2 max pooling, three dense layers; the first convolution pads, so
       that the first dense layer has the classical 400 inputs), 28x28 inputs scaled to [0, 1).
       The quantisers of the feature maps are shared over the positions of a map (one format per channel), as a
       streaming implementation needs.
Models on the accuracy/EBOPs Pareto front of the validation data are saved.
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
from hgq.layers import QBatchNormDense, QConv2D, QDense, QMaxPool2D  # noqa: E402
from hgq.utils.sugar import BetaScheduler, FreeEBOPs, ParetoFront, PieceWiseSchedule  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--data", required=True)
p.add_argument("--epochs", type=int, default=1500)
p.add_argument("--beta-end", type=float, default=1e-3)
p.add_argument("--beta-start", type=float, default=5e-7)
p.add_argument("--threads", type=int, default=6)
p.add_argument("--bn", action="store_true")
p.add_argument("--hidden", default="64,64,64")
p.add_argument("--batch", type=int, default=0)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--conv-weight", type=int, default=1, help="mnist: weight of the cost of the two convolutions against the dense layers")
p.add_argument("--balanced", action="store_true", help="weigh the two classes of unsw equally in loss and validation accuracy")
a = p.parse_args()
torch.set_num_threads(a.threads)
keras.utils.set_random_seed(a.seed)


def load(data):
    if data == "unsw":
        d = np.load("/mnt/data6/archive/prj_bk2/finn/notebooks/unsw_nb15_binarized.npz")["train"]
        d = d[np.random.default_rng(0).permutation(len(d))]
        x, y = d[:, :-1].astype(np.float32), d[:, -1:].astype(np.float32)
    else:
        d = np.load("/mnt/data6/finn_plus_work/hgq/data/mnist.npz")
        i = np.random.default_rng(0).permutation(len(d["xtr"]))
        x, y = (d["xtr"][i].astype(np.float32) / 256.0)[..., None], d["ytr"][i].astype(np.int64)
    nv = len(x) // 10
    return x[:-nv], y[:-nv], x[-nv:], y[-nv:]


xtr, ytr, xva, yva = load(a.data)
with (
    QuantizerConfigScope(place="all", default_q_type="kbi", overflow_mode="SAT_SYM"),
    QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP"),
    LayerConfigScope(enable_ebops=True, beta0=1e-6),
):
    if a.data == "unsw":
        layers = [keras.layers.Input((593,))]
        for h in a.hidden.split(","):
            layers.append((QBatchNormDense if a.bn else QDense)(int(h), activation="relu"))
            if a.dropout:
                layers.append(keras.layers.Dropout(a.dropout))
        layers.append(QDense(1))
        loss, metric, floor = keras.losses.BinaryCrossentropy(from_logits=True), keras.metrics.BinaryAccuracy(threshold=0.0, name="accuracy"), 0.90
        batch = a.batch or 8192
    else:
        with QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP", homogeneous_axis=(0, 1, 2)):
            conv = [
                keras.layers.Input((28, 28, 1)),
                # one kernel instance per layer (streaming), so the cost is not multiplied by the number of positions.
                # --conv-weight counts it more than once: the convolutions are unrolled into adders, the dense layers
                # are folded, so a bit of a convolution weight costs more hardware than a bit of a dense weight;
                # the format of the pixels is shared by the whole image and must not fall below one bit
                QConv2D(6, 5, padding="same", activation="relu", parallelization_factor=a.conv_weight,
                        iq_conf=QuantizerConfig("kif", "datalane", k0=False, i0=1, f0=4, fc=MinMax(0, 8), overflow_mode="WRAP", homogeneous_axis=(0, 1, 2))),
                QMaxPool2D(2),
                QConv2D(16, 5, activation="relu", parallelization_factor=a.conv_weight), QMaxPool2D(2),
            ]
        layers = conv + [keras.layers.Flatten(), QDense(120, activation="relu"), QDense(84, activation="relu"), QDense(10)]
        loss, metric, floor = keras.losses.SparseCategoricalCrossentropy(from_logits=True), "accuracy", 0.97
        batch = a.batch or 1024
    model = keras.Sequential(layers)
out = f"/mnt/data6/finn_plus_work/hgq/runs/{a.name}"
os.makedirs(out, exist_ok=True)
steps = int(np.ceil(len(xtr) / batch))
lr = keras.optimizers.schedules.CosineDecay(a.lr, a.epochs * steps)
wtr = wva = None
if a.balanced:  # from the class shares of the training file only: its test file has a different share of attacks
    prior = float(np.concatenate([ytr, yva]).mean())
    wtr, wva = (np.where(y[:, 0] > 0, 0.5 / prior, 0.5 / (1 - prior)).astype(np.float32) for y in (ytr, yva))
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, weighted_metrics=[metric])
else:
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=[metric])
beta = BetaScheduler(PieceWiseSchedule([(0, a.beta_start, "constant"), (a.epochs // 20, a.beta_start, "log"), (a.epochs, a.beta_end, "constant")]))
pareto = ParetoFront(out, ["val_accuracy", "ebops"], [1, -1], fname_format="ep{epoch}-acc{val_accuracy:.4f}-ebops{ebops:.0f}.keras",
                     enable_if=lambda logs: logs.get("val_accuracy", 0) > floor)


class Progress(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if epoch % max(1, a.epochs // 40) == 0 or epoch == a.epochs - 1:
            print(f"ep {epoch} loss {logs['loss']:.4f} acc {logs['accuracy']:.4f} val_acc {logs['val_accuracy']:.4f} ebops {logs['ebops']:.0f}", flush=True)


hist = model.fit(xtr, ytr, sample_weight=wtr, batch_size=batch, epochs=a.epochs, validation_data=(xva, yva) if wva is None else (xva, yva, wva), verbose=0, callbacks=[FreeEBOPs(), beta, pareto, Progress()])
h = hist.history
json.dump({k: [float(v) for v in vs] for k, vs in h.items()}, open(f"{out}/history.json", "w"))
print(a.name, "epochs", a.epochs, "final val_acc", round(h["val_accuracy"][-1], 4), "ebops", round(h["ebops"][-1]),
      "saved", len([f for f in os.listdir(out) if f.endswith(".keras")]))
