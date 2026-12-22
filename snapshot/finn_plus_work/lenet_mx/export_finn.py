# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Export a mixed LeNet-5 (hgq/train_mx.py: HGQ convolutions, lane N:M dense layers) as a FINN model in the form the
streamlining would give (2026-12-21): Im2Col + MatMul with integer weights, MultiThreshold, MaxPoolNHWC, Reshape.

Integer form. Every feature map travels as the integers of its quantiser, q = v * 2**f, with the f of its own channel.
A weight layer gets integer weights W * 2**(Fw + Fin - f_c) (Fw: the finest fraction of its weights, Fin: the finest
fraction of its inputs, f_c: the fraction of input c), so that its accumulator is the exact value times 2**(Fw + Fin).
The bias, the ReLU and all quantisers up to the next weight layer (that of the pooling and that of the next layer;
a max pooling commutes with them, they are monotone) become one threshold set per channel: the output is the
integer of the next layer's input quantiser. The last layer has no thresholds: its accumulator leaves the
accelerator, the bias of the classes is added outside (expected_output.npy holds the accumulators).

Rounding and overflow as in HGQ (round half up), except that the activations saturate where HGQ wraps (thresholds
are monotone); the report counts the test images on which that changes anything.

usage: export_finn.py CKPT.keras OUTDIR [--n-verify 1] [--n-board 64]
"""
import json
import os
import sys

os.environ["KERAS_BACKEND"] = "torch"
sys.path.append("/mnt/data6/finn_plus_work/hgq/site")
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import keras  # noqa: E402
import hgq  # noqa: E402, F401
import onnx  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402
from qonnx.core.datatype import DataType  # noqa: E402
from qonnx.core.modelwrapper import ModelWrapper  # noqa: E402
from qonnx.util.basic import qonnx_make_model  # noqa: E402

args = sys.argv[1:]
ck, out = args[0], Path(args[1]).resolve()
opt = lambda k, d=None: args[args.index(k) + 1] if k in args else d  # noqa: E731
n_verify, n_board = int(opt("--n-verify", "1")), int(opt("--n-board", "64"))
out.mkdir(parents=True, exist_ok=True)
model = keras.models.load_model(ck, compile=False)
d = np.load("/mnt/data6/finn_plus_work/hgq/data/mnist.npz")
xte, yte = (d["xte"].astype(np.float32) / 256.0)[..., None], d["yte"].astype(np.int64)
ref = np.asarray(model.predict(xte, batch_size=2000, verbose=0), dtype=np.float64)


def npy(v):
    return np.asarray(keras.ops.convert_to_numpy(v), dtype=np.float64)


def kif_of(lay, n):
    """(k, i, f) of a layer's input quantiser per channel, n channels."""
    q = lay.iq.quantizer
    assert q.round_mode == "RND" and q.overflow_mode in ("WRAP", "SAT", "SAT_SYM"), (q.round_mode, q.overflow_mode)
    res = []
    for v in q.kif:
        a = np.round(npy(v)).astype(np.int64)
        # stored as (1, 1, 1, C), (1, C) or a scalar shape: the last axis is the channel
        a = a.reshape(-1, a.shape[-1] if a.ndim else 1)
        assert np.all(a == a[:1]), "format not homogeneous over the positions"
        a = a[0]
        res.append(np.broadcast_to(a, (n,)).copy() if a.size in (1, n) else None)
        assert res[-1] is not None, (lay.name, a.shape, n)
    return tuple(res)


def q_int(v, k, i, f, wrap):
    """Integer of v in the format (k, i, f): round half up, then wrap (HGQ) or saturate."""
    s = np.floor(v * 2.0 ** f + 0.5)
    lo = np.where(k > 0, -(2.0 ** (i + f)), 0.0)
    hi = 2.0 ** (i + f) - 1
    if wrap:
        span = 2.0 ** (k + i + f)
        s = (s - lo) % span + lo
    else:
        s = np.clip(s, lo, hi)
    return np.where(k + i + f > 0, s, 0.0)


def windows(x, kh, kw, same):
    if same:
        x = np.pad(x, ((0, 0), (kh // 2, kh // 2), (kw // 2, kw // 2), (0, 0)))
    w = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(1, 2))
    return np.ascontiguousarray(w.transpose(0, 1, 2, 4, 5, 3)).reshape(*w.shape[:3], -1)


def frac_of(a, limit=40):
    """Smallest F with a * 2**F integral everywhere."""
    for F in range(-limit, limit):
        s = a * 2.0 ** F
        if np.all(s == np.round(s)):
            return F
    raise ValueError("no binary fraction")


# ------------------------------------------------------------------ the layers, with the quantisers between them
layers = [l for l in model.layers if type(l).__name__ != "InputLayer"]
wl = []  # weight layers: dict(kind, W (rows, cout), b, relu, in_q, post_q [chain of (k,i,f) per out channel], pools)
pending = []  # quantisers read after the current weight layer, before the next
for lay in layers:
    kind = type(lay).__name__
    if kind == "Flatten":
        continue
    if kind in ("QMaxPool2D", "QMaxPooling2D"):
        n = wl[-1]["cout"]
        wl[-1]["post"].append(kif_of(lay, n))
        wl[-1]["pool"] = True
        continue
    if kind == "QConv2D":
        W = npy(lay.qkernel)
        kh, kw, cin, cout = W.shape
        W = W.reshape(kh * kw * cin, cout)
        meta = dict(conv=True, k=kh, cin=cin, same=lay.padding == "same")
    else:
        W = npy(lay.qkernel)
        cin, cout = W.shape
        meta = dict(conv=False, cin=cin)
    in_q = kif_of(lay, cin)
    if wl:
        # a dense layer's input format is one for all inputs: keep it per output channel of the layer before
        wl[-1]["post"].append(in_q if meta["conv"] else tuple(e[:wl[-1]["cout"]] for e in in_q))
    b = npy(lay.qbias) if lay.use_bias else np.zeros(cout)
    relu = lay.activation is not None and lay.activation.__name__ == "relu"
    wl.append(dict(name=lay.name, W=W, b=b, relu=relu, in_q=in_q, post=[], pool=False, cout=cout, **meta))

# the dense input quantisers are homogeneous: one format for all 400 / 120 / 84 inputs
for L in wl:
    if not L["conv"]:
        for e in L["in_q"]:
            assert np.all(e == e[0]), (L["name"], "dense input format not homogeneous")


# ------------------------------------------------------------------ reference integer network (saturating or wrapping)
def run(x, wrap):
    """Exact fixed-point network; returns the accumulators of the last layer (values = acc * 2**-F + b) and its F."""
    L0 = wl[0]
    k, i, f = L0["in_q"]
    v = q_int(x, k[0], i[0], f[0], wrap) * 2.0 ** -f[0]  # first quantiser: one format for the image
    for li, L in enumerate(wl):
        if L["conv"]:
            rows = windows(v, L["k"], L["k"], L["same"])
        else:
            rows = v.reshape(len(v), -1)
        acc = rows @ L["W"] + L["b"]
        if li == len(wl) - 1:
            return acc
        if L["relu"]:
            acc = np.maximum(acc, 0)
        y = acc
        for (qk, qi, qf) in L["post"][:1]:  # the quantiser right after the layer (pooling's, or the next layer's)
            y = q_int(y, qk, qi, qf, wrap) * 2.0 ** -qf
        if L["pool"]:
            n, h, w_, c = y.shape
            y = y.reshape(n, h // 2, 2, w_ // 2, 2, c).max(axis=(2, 4))
        for (qk, qi, qf) in L["post"][1:]:
            y = q_int(y, qk, qi, qf, wrap) * 2.0 ** -qf
        v = y
    return v


xs = xte.astype(np.float64)
out_wrap = np.concatenate([run(xs[j:j + 2000], True) for j in range(0, len(xs), 2000)])
out_sat = np.concatenate([run(xs[j:j + 2000], False) for j in range(0, len(xs), 2000)])
info = dict(ckpt=str(ck), keras_accuracy=float((ref.argmax(1) == yte).mean()),
            wrap_matches_keras=bool(np.array_equal(out_wrap, ref)), wrap_max_abs_diff=float(np.abs(out_wrap - ref).max()),
            sat_accuracy=float((out_sat.argmax(1) == yte).mean()),
            sat_images_differing=int(np.any(out_sat != out_wrap, axis=1).sum()),
            sat_decisions_differing=int((out_sat.argmax(1) != out_wrap.argmax(1)).sum()))
print(json.dumps(info), flush=True)

# ------------------------------------------------------------------ integer weights and thresholds
nodes, inits, dtypes, vinfo = [], [], {}, []
k0, i0, f0 = (e[0] for e in wl[0]["in_q"])
in_bits = int(k0 + i0 + f0)
x_name = "global_in"
in_dt = DataType[f"UINT{in_bits}"] if k0 == 0 else DataType[f"INT{in_bits}"]
dtypes[x_name] = in_dt
shape = [1, 28, 28, 1]
fin_c = np.full(1, f0)  # fraction of every input channel of the current layer
cur = x_name
report = dict(info, layers=[])
for li, L in enumerate(wl):
    W = L["W"]
    cin = L["cin"]
    # per row: the fraction of its input channel
    row_f = np.tile(fin_c, W.shape[0] // len(fin_c))  # rows in (ky, kx, c) or (h, w, c) order, c fastest
    Fin = int(fin_c.max())
    Fw = frac_of(W)
    Wi = W * 2.0 ** (Fw + Fin - row_f)[:, None]
    assert np.all(Wi == np.round(Wi))
    Wi = np.round(Wi)
    F = Fw + Fin  # accumulator = value * 2**F
    wmax = int(np.abs(Wi).max())
    wbits = int(np.ceil(np.log2(wmax + 1))) + 1 if wmax else 2
    wdt = DataType[f"INT{wbits}"]
    # input integer range of this layer (per row)
    tag = f"L{li}"
    if L["conv"]:
        kk = L["k"]
        pad = kk // 2 if L["same"] else 0
        oh = shape[1] + 2 * pad - kk + 1
        im = f"{tag}_im2col"
        nodes.append(helper.make_node("Im2Col", [cur], [im], domain="qonnx.custom_op.general", name=f"Im2Col_{li}",
                                      stride=[1, 1], kernel_size=[kk, kk], input_shape=str(tuple(shape)),
                                      pad_amount=[pad, pad, pad, pad], pad_value=0, dilations=[1, 1]))
        vinfo.append(helper.make_tensor_value_info(im, TensorProto.FLOAT, [1, oh, oh, kk * kk * cin]))
        mm_in, oshape = im, [1, oh, oh, L["cout"]]
    else:
        if len(shape) == 4:
            rs = f"{tag}_flat"
            inits.append(onnx.numpy_helper.from_array(np.array([1, -1], dtype=np.int64), f"{tag}_shape"))
            nodes.append(helper.make_node("Reshape", [cur, f"{tag}_shape"], [rs], name=f"Reshape_{li}"))
            vinfo.append(helper.make_tensor_value_info(rs, TensorProto.FLOAT, [1, int(np.prod(shape[1:]))]))
            mm_in = rs
        else:
            mm_in = cur
        oshape = [1, L["cout"]]
    acc = f"{tag}_acc"
    inits.append(onnx.numpy_helper.from_array(Wi.astype(np.float32), f"{tag}_W"))
    dtypes[f"{tag}_W"] = wdt
    nodes.append(helper.make_node("MatMul", [mm_in, f"{tag}_W"], [acc], name=f"MatMul_{li}"))
    vinfo.append(helper.make_tensor_value_info(acc, TensorProto.FLOAT, oshape))
    lrep = dict(name=L["name"], conv=L["conv"], rows=int(W.shape[0]), cout=int(L["cout"]), weight_dtype=wdt.name,
                Fw=int(Fw), Fin=int(Fin), nonzeros=int((Wi != 0).sum()), density=float((Wi != 0).mean()))
    if li == len(wl) - 1:
        cur, shape = acc, oshape
        report["out_frac"] = int(F)
        report["out_bias"] = L["b"].tolist()
        report["layers"].append(lrep)
        break
    # accumulator range per output channel, from the input integer range of every row
    if li == 0:
        qmin_r, qmax_r = np.zeros(W.shape[0]), np.full(W.shape[0], 2.0 ** in_bits - 1)
    else:
        qmax_c = prev_qmax
        qmin_r = np.zeros(W.shape[0])
        qmax_r = np.tile(qmax_c, W.shape[0] // len(qmax_c))
    amax = np.maximum(Wi * qmax_r[:, None], Wi * qmin_r[:, None]).sum(0)
    amin = np.minimum(Wi * qmax_r[:, None], Wi * qmin_r[:, None]).sum(0)
    # output: the integer of the last quantiser of the chain, per channel
    post = L["post"]
    qk, qi, qf = post[-1]
    nlev = np.where(qk + qi + qf > 0, 2.0 ** (qi + qf) - 1, 0).astype(np.int64)  # outputs are >= 0 after ReLU
    assert L["relu"]
    T = int(nlev.max())

    def g(a, c):
        """Output integer of channel c for accumulator a (numpy array of ints)."""
        y = np.maximum(a * 2.0 ** -F + L["b"][c], 0)
        for (k_, i_, f_) in post:
            y = q_int(y, k_[c], i_[c], f_[c], False) * 2.0 ** -f_[c]
        return np.round(y * 2.0 ** qf[c]).astype(np.int64)

    thr = np.zeros((L["cout"], T))
    for c in range(L["cout"]):
        lo, hi = int(amin[c]), int(amax[c]) + 1
        for j in range(1, T + 1):
            if j > nlev[c] or g(np.array([hi - 1]), c)[0] < j:
                thr[c, j - 1] = hi  # never reached
                continue
            a, b_ = lo, hi - 1  # smallest a in [lo, hi-1] with g(a) >= j
            if g(np.array([a]), c)[0] >= j:
                thr[c, j - 1] = a
                continue
            while b_ - a > 1:
                m = (a + b_) // 2
                if g(np.array([m]), c)[0] >= j:
                    b_ = m
                else:
                    a = m
            thr[c, j - 1] = b_
    obits = int(np.ceil(np.log2(T + 1))) if T > 0 else 1
    odt = DataType[f"UINT{obits}"]
    mt = f"{tag}_act"
    inits.append(onnx.numpy_helper.from_array(thr.astype(np.float32), f"{tag}_thr"))
    nodes.append(helper.make_node("MultiThreshold", [acc, f"{tag}_thr"], [mt], domain="qonnx.custom_op.general",
                                  name=f"MultiThreshold_{li}", out_dtype=odt.name, out_scale=1.0, out_bias=0.0,
                                  data_layout="NHWC" if L["conv"] else "NC"))
    vinfo.append(helper.make_tensor_value_info(mt, TensorProto.FLOAT, oshape))
    dtypes[mt] = odt
    cur, shape = mt, oshape
    if L["pool"]:
        pl = f"{tag}_pool"
        shape = [1, shape[1] // 2, shape[2] // 2, shape[3]]
        nodes.append(helper.make_node("MaxPoolNHWC", [cur], [pl], domain="qonnx.custom_op.general", name=f"MaxPool_{li}",
                                      kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0]))
        vinfo.append(helper.make_tensor_value_info(pl, TensorProto.FLOAT, shape))
        dtypes[pl] = odt
        cur = pl
    fin_c = np.asarray(qf, dtype=np.int64)
    prev_qmax = nlev.astype(np.float64)
    lrep.update(out_dtype=odt.name, thresholds=int(T))
    report["layers"].append(lrep)

graph = helper.make_graph(nodes, "lenet_mx",
                          [helper.make_tensor_value_info(x_name, TensorProto.FLOAT, [1, 28, 28, 1])],
                          [helper.make_tensor_value_info(cur, TensorProto.FLOAT, shape)], inits,
                          value_info=[v for v in vinfo if v.name != cur])
m = ModelWrapper(qonnx_make_model(graph, producer_name="lenet_mx_export"))
for t, dt in dtypes.items():
    m.set_tensor_datatype(t, dt)
m.save(str(out / "model.onnx"))

# ------------------------------------------------------------------ check the ONNX model against the integer network
from qonnx.core.onnx_exec import execute_onnx  # noqa: E402

qx = q_int(xs, k0, i0, f0, False).astype(np.float32)  # host-side input quantisation: integers of the first quantiser
sat_acc = np.round((out_sat - np.asarray(report["out_bias"])) * 2.0 ** report["out_frac"])
n_chk = int(opt("--n-check", "200"))
got = np.stack([execute_onnx(m, {x_name: qx[j:j + 1]})[cur][0] for j in range(n_chk)])
report["onnx_matches_integer_network"] = bool(np.array_equal(got, sat_acc[:n_chk]))
report["onnx_checked"] = n_chk
np.save(out / "input.npy", qx[:n_verify])
np.save(out / "expected_output.npy", sat_acc[:n_verify].astype(np.float32))
np.save(out / "board_input.npy", qx[:n_board].astype(np.int64))
np.save(out / "board_expected.npy", sat_acc[:n_board].astype(np.int64))
np.save(out / "test_input.npy", qx.astype(np.uint8 if in_bits <= 8 else np.int32))
np.save(out / "test_acc.npy", sat_acc.astype(np.int64))
json.dump(report, open(out / "export_report.json", "w"), indent=1)
print(json.dumps({k: report[k] for k in ("onnx_matches_integer_network", "onnx_checked", "out_frac")}))
for l in report["layers"]:
    print(l)
