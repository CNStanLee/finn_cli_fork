#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Board run of a FINN ResNet-18 (W3A3, CIFAR-100) xclbin on the Alveo U55C, for measured card power.

The xclbin holds three kernels: StreamingDataflowPartition_0 (input DMA, reads the stimulus from card memory),
StreamingDataflowPartition_1 (the network, AXI-stream only) and StreamingDataflowPartition_2 (output DMA).
Stimulus: the 10000 CIFAR-100 test images, normalised as in the accuracy evaluation, NHWC, one float32 per 32-bit beat.
Every output (100 float32 scores per image) is compared with the reference of the integer network.

Phases (the power sampler runs outside this program, on the same clock):
  PHASE,LOADED     xclbin loaded, buffers on the card, kernels idle   -> --idle seconds
  PHASE,ACT_START  passes over the test set, back to back             -> about --act seconds
  PHASE,ACT_END    kernels idle again                                 -> --post seconds
usage: host.py --xclbin X --expected E [--selfcheck]      (--selfcheck: data and pyxrt API only, the card is not touched)
       host.py --xclbin NULL.xclbin --null               (null xclbin: the input DMA feeds the output DMA directly)
With --null the active phase copies the stimulus through the two DMA kernels at full rate (about 130 times the data rate
of a network run) and checks that it comes back unchanged; the card power in LOADED is the baseline of the designs.
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, IN_BYTES, OUT_WORDS = 10000, 32 * 32 * 3 * 4, 100
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.2470, 0.2435, 0.2616], np.float32).reshape(1, 3, 1, 1)


def say(*a):
    print(*a, flush=True)


def phase(name):
    say(f"PHASE,{name},t={time.time():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--expected")
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--device", default="0000:01:00.1")
    ap.add_argument("--idle", type=float, default=20.0)
    ap.add_argument("--act", type=float, default=60.0)
    ap.add_argument("--post", type=float, default=20.0)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()

    # ---- stimulus and reference (before the card is touched)
    u8 = np.fromfile(os.path.join(HERE, "cifar100_test_u8.bin"), np.uint8).reshape(N, 3, 32, 32)
    labels = np.fromfile(os.path.join(HERE, "cifar100_test_labels.bin"), np.uint8)
    x = (u8.astype(np.float32) / np.float32(255.0) - MEAN) / STD
    stim = np.ascontiguousarray(x.transpose(0, 2, 3, 1)).astype("<f4")
    want = open(os.path.join(HERE, "cifar100_test_nhwc_f32.sha256")).read().split()[0]
    got = hashlib.sha256(stim.tobytes()).hexdigest()
    say(f"stimulus {stim.shape} float32, sha256 {'matches' if got == want else 'DIFFERS from'} the build machine's")
    if a.null:
        out_reps, out_bytes = N * IN_BYTES // (OUT_WORDS * 4), N * IN_BYTES      # 307200 output transfers of 400 bytes
        say(f"null run: {N} input frames = {out_reps} output transfers per pass")
    else:
        out_reps, out_bytes = N, N * OUT_WORDS * 4
        exp = np.fromfile(a.expected, "<f4").reshape(N, OUT_WORDS)
        exp_cls = exp.argmax(1)
        tol = 1e-4 * float(np.abs(exp).max())
        say(f"reference {exp.shape}, top-1 of the reference {(exp_cls == labels).mean() * 100:.2f} %, "
            f"largest |score| {np.abs(exp).max():.4g}, score tolerance {tol:.3g}")
    if got != want or len(labels) != N or stim.nbytes != N * IN_BYTES:
        say("RESULT=FAIL stimulus"); say("DONE"); return 3

    import pyxrt
    say("pyxrt", getattr(pyxrt, "__file__", "?"))
    need = {"device": ["load_xclbin"], "kernel": ["group_id"], "run": ["set_arg", "start", "wait", "state"],
            "bo": ["write", "read", "sync"]}
    missing = [f"{c}.{m}" for c, ms in need.items() for m in ms if not hasattr(getattr(pyxrt, c, None), m)]
    for e in ("XCL_BO_SYNC_BO_TO_DEVICE", "XCL_BO_SYNC_BO_FROM_DEVICE"):
        if not hasattr(pyxrt.xclBOSyncDirection, e):
            missing.append(e)
    say("pyxrt API:", "complete" if not missing else f"MISSING {missing}")
    if a.selfcheck:
        say(f"xclbin {a.xclbin}: {os.path.getsize(a.xclbin)} bytes")
        say("RESULT=PASS selfcheck" if not missing else "RESULT=FAIL selfcheck"); say("DONE")
        return 0 if not missing else 4
    if missing:
        say("RESULT=FAIL pyxrt"); say("DONE"); return 4

    # ---- card
    t0 = time.time()
    dev = pyxrt.device(a.device)
    uuid = dev.load_xclbin(a.xclbin)
    say(f"xclbin loaded in {time.time() - t0:.1f} s")
    idma = pyxrt.kernel(dev, uuid, "StreamingDataflowPartition_0")
    odma = pyxrt.kernel(dev, uuid, "StreamingDataflowPartition_2")
    normal = pyxrt.bo.flags.normal if hasattr(pyxrt.bo, "flags") else pyxrt.bo.normal
    ibo = pyxrt.bo(dev, stim.nbytes, normal, idma.group_id(0))
    obo = pyxrt.bo(dev, out_bytes, normal, odma.group_id(0))
    say(f"buffers: in {stim.nbytes} bytes in memory group {idma.group_id(0)}, out {out_bytes} bytes in group {odma.group_id(0)}")
    ibo.write(stim.view(np.uint8).reshape(-1), 0)
    ibo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, stim.nbytes, 0)
    zero = np.zeros(out_bytes, np.uint8)
    obo.write(zero, 0)
    obo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, zero.nbytes, 0)

    phase("LOADED")
    time.sleep(a.idle)

    outs, times, ok = [], [], True
    phase("ACT_START")
    t_act = time.time()
    # until --act seconds have passed (2026-12-21: was at most 8 passes outside a null run, 6.8 s at 11.9k FPS)
    for p in range(1000):
        tp = time.time()
        orun = pyxrt.run(odma); orun.set_arg(0, obo); orun.set_arg(1, out_reps); orun.start()
        irun = pyxrt.run(idma); irun.set_arg(0, ibo); irun.set_arg(1, N); irun.start()
        so = orun.wait(120000)
        si = irun.wait(1000)
        dt = time.time() - tp
        if "COMPLETED" not in str(so) or "COMPLETED" not in str(si):
            say(f"pass {p}: kernels did not complete (output DMA {so}, input DMA {si}) after {dt:.1f} s")
            ok = False
            break
        times.append(dt)
        if a.null:                      # read back and compare only the first and the last pass: keeps the DMAs busy
            last = time.time() - t_act >= a.act - dt
            if p == 0 or last:
                obo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, out_bytes, 0)
                outs.append(np.array(obo.read(out_bytes, 0)).view(np.uint8).copy())
            if last:
                break
            continue
        obo.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, out_bytes, 0)
        outs.append(np.array(obo.read(out_bytes, 0)).view(np.uint8).copy())
        if time.time() - t_act >= a.act - dt / 2:
            break
    phase("ACT_END")
    t_end = time.time()

    # ---- check (during the idle phase after the run)
    frames = mism = 0
    for p, raw in enumerate(outs):
        if a.null:
            ref = stim.view(np.uint8).reshape(-1)
            nbad = int((raw != ref).reshape(N, IN_BYTES).any(1).sum())
            say(f"null check {p}: frames that differ from the stimulus after the two DMAs: {nbad} of {N}")
            mism += nbad
            continue
        out = raw.view("<f4").reshape(N, OUT_WORDS)
        cls = out.argmax(1)
        diff = np.abs(out - exp)
        diff[~np.isfinite(diff)] = np.inf
        bad = np.flatnonzero((cls != exp_cls) | (diff.max(1) > tol))
        exact = int((out.view(np.uint32) == exp.view(np.uint32)).all(1).sum())
        say(f"pass {p}: {N} frames in {times[p]:.3f} s = {N / times[p]:.1f} frames/s; frames that differ from the reference "
            f"(class or a score beyond the tolerance) {len(bad)}, of which class differs {int((cls != exp_cls).sum())}; "
            f"bit-identical score vectors {exact}; max |score difference| {float(diff.max()):.3g}; "
            f"top-1 on the board {(cls == labels).mean() * 100:.2f} %")
        for k in bad[:5]:
            say(f"   frame {k}: board class {cls[k]}, reference {exp_cls[k]}, label {labels[k]}, max |score difference| {float(diff[k].max()):.3g}")
        frames += N
        mism += len(bad)
    if a.null:
        frames = N * len(times)
        say(f"null passes: {len(times)} in {sum(times):.2f} s, {np.mean(times) * 1e3:.1f} ms per pass = "
            f"{stim.nbytes / np.mean(times) / 1e6:.0f} MB/s through the DMAs")
    elif outs:
        same = all(np.array_equal(outs[0], o) for o in outs[1:])
        say(f"passes: {len(outs)}, outputs of all passes identical: {same}; active phase {sum(times):.2f} s")
    time.sleep(max(0.0, a.post - (time.time() - t_end)))
    phase("END")
    say(f"FRAMES={frames}")
    say(f"MISMATCHES={mism}")
    say("RESULT=PASS" if ok and frames > 0 and mism == 0 else "RESULT=FAIL")
    say("DONE")
    return 0 if ok and frames > 0 and mism == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
