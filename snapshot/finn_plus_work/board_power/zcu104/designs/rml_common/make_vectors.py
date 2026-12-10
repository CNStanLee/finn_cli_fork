#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Vectors of the board-power harness for the RadioML transformers (rml_finn: pareto/rml/build_dense,
rml_ours: pareto/rml/build_1of4_ft4; FINN stitched IPs, AXI-stream 32-bit FLOAT32 in / 8-bit INT8 out).

Frames (4, cycled by the harness): frame 0 = the reference input of the RadioML model
(finn-transformers/radioml/inp.npy, the input of expected_dense.npy / expected_1of4.npy), frames 1..3 = the first
three samples of the evaluation split (accuracy/rml/eval2000.npz, the same preprocessing). One frame is 1024 x 2
float32 values = 2048 input beats (element order of the (1, 1, 1024, 2) tensor, PE = 1, IEEE single bits), and
24 output beats (INT8 class scores; the network output is score x 0.09084515, a Mul outside the stitched IP).

usage (FINN env, PYTHONPATH of paper-rml2):
  make_vectors.py <design> inputs             -> designs/<design>/in.mem, ref_python.txt (FINN's model of the build)
  make_vectors.py <design> expected <sim.txt> [<sim2.txt> ...]
        -> designs/<design>/out.mem from the first simulation (tb_stitched.sv output, 2 passes), the comparison
           with the Python model and with the recorded reference (expected_*.npy), and that every further
           simulation gives the same beats; report in designs/<design>/functional_check.txt"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
RML = Path("/mnt/data6/finn_plus_work/pareto/rml")
BUILD = {"rml_finn": "build_dense", "rml_ours": "build_1of4_ft4"}
RECORDED = {"rml_finn": ("expected_dense.npy", "build_dense"), "rml_ours": ("expected_1of4.npy", "build_1of4")}
SCALE = np.float32(0.09084515)
FRAME_BEATS, OUT_BEATS = 2048, 24


def frames():
    x0 = np.load("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/inp.npy").reshape(1024, 2)
    z = np.load("/mnt/data6/finn_plus_work/accuracy/rml/eval2000.npz")
    xs = [x0] + [z["x"][i] for i in range(3)]
    labels = [int(np.load("/mnt/data6/prj/finn_cli_fork/models/transformer/finn-transformers/radioml/cls.npy")[0])] + \
             [int(z["y"][i]) for i in range(3)]
    return np.stack(xs).astype(np.float32), labels


def model_out(build, xs):
    from qonnx.core.modelwrapper import ModelWrapper
    from finn.core.onnx_exec import execute_onnx
    m = ModelWrapper(str(RML / build / "output/intermediate_models/step_streamline.onnx"))
    i, o = m.graph.input[0].name, m.graph.output[0].name
    ys = [execute_onnx(m, {i: x.reshape(m.get_tensor_shape(i))})[o].ravel() for x in xs]
    q = [np.round(y / SCALE).astype(np.int64) for y in ys]
    for y, qq in zip(ys, q):
        assert np.array_equal((qq.astype(np.float32) * SCALE), y.astype(np.float32)) or np.abs(qq * SCALE - y).max() < 1e-4
        assert qq.min() >= -128 and qq.max() <= 127
    return np.stack(q)


def read_sim(fn):
    beats, ins, done = [], [], None
    for line in Path(fn).read_text().split("\n"):
        p = line.split()
        if not p:
            continue
        if p[0] == "IN":
            ins.append(int(p[2]))
        elif p[0] == "SIM_MESSAGES":
            continue
        elif p[0] in ("DONE", "TIMEOUT"):
            done = (p[0], int(p[1]), int(p[2]))
        else:
            beats.append((int(p[1]), int(p[2], 16)))
    return beats, ins, done


def s8(v):
    return v - 256 if v >= 128 else v


def main():
    d, what = sys.argv[1], sys.argv[2]
    dd = HERE / d
    xs, labels = frames()
    if what == "inputs":
        bits = xs.reshape(-1).view(np.uint32)
        (dd / "in.mem").write_text("".join(f"{int(b):08x}\n" for b in bits))
        q = model_out(BUILD[d], xs)
        (dd / "ref_python.txt").write_text(
            f"# FINN's streamlined model of {BUILD[d]} (step_streamline.onnx, qonnx execution), INT8 class scores of the\n"
            f"# 4 frames of in.mem (network output = score x {SCALE}); labels {labels}\n"
            + "".join(" ".join(str(int(v)) for v in r) + "\n" for r in q))
        print(f"{d}: in.mem {bits.size} beats; Python model argmax {list(q.argmax(1))}, labels {labels}")
        return
    sims = sys.argv[3:]
    q = np.array([[int(v) for v in l.split()] for l in (dd / "ref_python.txt").read_text().split("\n")
                  if l and not l.startswith("#")])
    rep = []
    beats, ins, done = read_sim(sims[0])
    npass = len(beats) // (4 * OUT_BEATS)
    assert done and done[0] == "DONE" and npass >= 2 and len(beats) == npass * 4 * OUT_BEATS, (done, len(beats))
    v = np.array([s8(b) for _, b in beats]).reshape(npass, 4, OUT_BEATS)
    msg = [l for l in Path(sims[0]).read_text().split("\n") if l.startswith("SIM_MESSAGES")]
    rep.append(f"simulation 1: {sims[0]} ({npass} passes of the 4 frames; {msg[0] if msg else 'no message count'})")
    same = all(np.array_equal(v[0], v[k]) for k in range(1, npass))
    rep.append(f"  every pass equals pass 1 (the frames do not influence each other): {same}")
    assert same
    cyc_out = [beats[i * OUT_BEATS][0] for i in range(4 * npass)]
    rep.append(f"  first input beat accepted at cycle {ins[0]}; first output beat at cycle {beats[0][0]} "
               f"(latency {beats[0][0] - ins[0]} cycles); frame starts (input) {ins}; frame ends (first output beat) {cyc_out}")
    iv = np.diff(cyc_out[4:8])
    last = beats[OUT_BEATS - 1][0]
    rep.append(f"  frame 0: last output beat at cycle {last} (first input beat to last output beat {last - ins[0]} cycles); "
               f"output beat spacing in frame 0 {sorted(set(int(beats[i + 1][0] - beats[i][0]) for i in range(OUT_BEATS - 1)))}")
    rep.append(f"  output interval of frames 5..8 (steady state): {[int(e) for e in iv]} cycles")
    for f in range(4):
        same = np.array_equal(v[0, f], q[f])
        diff = np.abs(v[0, f] - q[f])
        rep.append(f"  frame {f} (label {labels[f]}): simulation {[int(e) for e in v[0, f]]}")
        rep.append(f"           Python model        {[int(e) for e in q[f]]}")
        rep.append(f"           equal: {same}; elements that differ {int((diff > 0).sum())} of {OUT_BEATS}, max |diff| {int(diff.max())} LSB; "
                   f"argmax simulation {int(v[0, f].argmax())}, model {int(q[f].argmax())}")
    rec, rec_build = RECORDED[d]
    r = np.round(np.load(RML / rec).ravel() / SCALE).astype(np.int64)
    rep.append(f"  recorded reference {rec} (made with the model of {rec_build}): {[int(e) for e in r]}")
    rep.append(f"  frame 0 equal to the recorded reference: {np.array_equal(v[0, 0], r)}")
    for s in sims[1:]:
        b2, _, dn = read_sim(s)
        same = dn and dn[0] == "DONE" and [x for _, x in b2][:len(beats)] == [x for _, x in beats][:len(b2)]
        rep.append(f"simulation {s}: output beats identical to simulation 1: {same}; timing identical: {b2 == beats}")
        assert same
    (dd / "out.mem").write_text("".join(f"{int(b) & 0xff:02x}\n" for b in v[0].reshape(-1)))
    rep.append(f"out.mem: the 96 output beats of simulation 1 (4 frames x 24 INT8 scores)")
    (dd / "functional_check.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
