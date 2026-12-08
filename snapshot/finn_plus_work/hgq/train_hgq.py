"""HGQ training of the JSC MLP (16-64-32-32-5) on the same data and split as ../jsc/train.py.
Models on the accuracy/EBOPs Pareto front (validation: the last 10% of the training data) are saved.

usage: train_hgq.py NAME [EPOCHS=1500] [BETA_END=1e-3] [THREADS=6]
"""
import os
import sys
os.environ["KERAS_BACKEND"] = "torch"
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
import numpy as np
import torch
import keras
from hgq.config import LayerConfigScope, QuantizerConfigScope
from hgq.layers import QDense
from hgq.utils.sugar import BetaScheduler, FreeEBOPs, ParetoFront, PieceWiseSchedule

name = sys.argv[1]
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
beta_end = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 6)
keras.utils.set_random_seed(0)
d = np.load("/mnt/data6/finn_plus_work/jsc/data/jsc.npz")
nv = len(d["xtr"]) // 10
xtr, ytr, xva, yva = d["xtr"][:-nv], d["ytr"][:-nv], d["xtr"][-nv:], d["ytr"][-nv:]

with (
    QuantizerConfigScope(place="all", default_q_type="kbi", overflow_mode="SAT_SYM"),
    QuantizerConfigScope(place="datalane", default_q_type="kif", overflow_mode="WRAP"),
    LayerConfigScope(enable_ebops=True, beta0=1e-6),
):
    model = keras.Sequential([
        keras.layers.Input((16,)),
        QDense(64, activation="relu"),
        QDense(32, activation="relu"),
        QDense(32, activation="relu"),
        QDense(5),
    ])
out = f"/mnt/data6/finn_plus_work/hgq/runs/{name}"
os.makedirs(out, exist_ok=True)
steps = int(np.ceil(len(xtr) / 16600))
lr = keras.optimizers.schedules.CosineDecay(3e-3, epochs * steps)
model.compile(optimizer=keras.optimizers.Adam(lr), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
beta = BetaScheduler(PieceWiseSchedule([(0, 5e-7, "constant"), (epochs // 20, 5e-7, "log"), (epochs, beta_end, "constant")]))
pareto = ParetoFront(out, ["val_accuracy", "ebops"], [1, -1], fname_format="ep{epoch}-acc{val_accuracy:.4f}-ebops{ebops:.0f}.keras",
                     enable_if=lambda logs: logs.get("val_accuracy", 0) > 0.735)
hist = model.fit(xtr, ytr, batch_size=16600, epochs=epochs, validation_data=(xva, yva), verbose=0, callbacks=[FreeEBOPs(), beta, pareto])
h = hist.history
import json
json.dump({k: [float(v) for v in vs] for k, vs in h.items()}, open(f"{out}/history.json", "w"))
print(name, "epochs", epochs, "final val_acc", round(h["val_accuracy"][-1], 4), "ebops", round(h["ebops"][-1]), "saved", len([f for f in os.listdir(out) if f.endswith(".keras")]))
