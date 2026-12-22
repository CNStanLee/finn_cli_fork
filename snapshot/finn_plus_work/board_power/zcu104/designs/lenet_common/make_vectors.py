#!/usr/bin/env python3
# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Vectors of the board-power harness for the mixed LeNet-5 (lenet_mx/full/<build>, 2026-12-21): FINN stitched IP,
AXI stream of the quantised pixels in, the accumulators of the last layer out.

Frames: the first NFRAMES MNIST test images, as the integers of the network's first quantiser (exported by
lenet_mx/export_finn.py, board_input.npy). Input beats: the elements of the folded input shape of the first node,
element 0 in the least significant bits, each element padded to its datatype width, the beat to a multiple of 8.
Expected: board_expected.npy = the integer network (equal to Keras, checked by the export) for the same images,
packed the same way from the folded output shape of the last node (two's complement in the element width).

usage (FINN env, PYTHONPATH of the build tree): make_vectors.py <design dir> <build dir> <export dir> [NFRAMES]
writes in.mem, out.mem and vectors.json (widths, beats per frame) in <design dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp

dd, bd, ed = (Path(a).resolve() for a in sys.argv[1:4])
nfr = int(sys.argv[4]) if len(sys.argv) > 4 else 8
m = ModelWrapper(str(bd / "output/intermediate_models/step_create_stitched_ip.onnx"))
first, last = getCustomOp(m.graph.node[0]), getCustomOp(m.graph.node[-1])
idt, odt = first.get_input_datatype(0), last.get_output_datatype(0)
ifs, ofs = first.get_folded_input_shape(0), last.get_folded_output_shape(0)
in_el, out_el = int(ifs[-1]), int(ofs[-1])
in_bits, out_bits = idt.bitwidth(), odt.bitwidth()
in_w = -(-in_el * in_bits // 8) * 8
out_w = -(-out_el * out_bits // 8) * 8
x = np.load(ed / "board_input.npy")[:nfr].reshape(nfr, -1)
y = np.load(ed / "board_expected.npy")[:nfr].reshape(nfr, -1)
assert x.shape[1] % in_el == 0 and y.shape[1] % out_el == 0


def pack(vals, bits, width):
    lines = []
    for beat in vals:
        v = 0
        for j, e in enumerate(beat):
            e = int(e)
            assert -(1 << (bits - 1)) <= e < (1 << bits), (e, bits)
            v |= (e & ((1 << bits) - 1)) << (j * bits)
        lines.append(f"{v:0{width // 4}x}")
    return lines


ins = pack(x.reshape(-1, in_el), in_bits, in_w)
outs = pack(y.reshape(-1, out_el), out_bits, out_w)
(dd / "in.mem").write_text("\n".join(ins) + "\n")
(dd / "out.mem").write_text("\n".join(outs) + "\n")
info = dict(build=str(bd), export=str(ed), frames=nfr, in_dtype=idt.name, out_dtype=odt.name, in_elems_per_beat=in_el,
            out_elems_per_beat=out_el, IN_W=in_w, OUT_W=out_w, in_beats_per_frame=x.shape[1] // in_el,
            out_beats_per_frame=y.shape[1] // out_el, N_IN=len(ins), N_OUT=len(outs),
            first_node=m.graph.node[0].name, last_node=m.graph.node[-1].name)
json.dump(info, open(dd / "vectors.json", "w"), indent=1)
print(json.dumps(info))
