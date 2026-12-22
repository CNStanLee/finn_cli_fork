# Copyright (C) 2026, Changhong Li
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""stim.py <reference .bin> <images> <in.mem> <ref.mem>: the first images of the CIFAR-100 test set as 32-bit words and their reference scores."""
import sys

import numpy as np

D = "/mnt/data6/finn_plus_work/board_power/u55c/data/"
MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.2470, 0.2435, 0.2616], np.float32).reshape(1, 3, 1, 1)
n = int(sys.argv[2])
u8 = np.fromfile(D + "cifar100_test_u8.bin", np.uint8).reshape(-1, 3, 32, 32)[:n]
x = (u8.astype(np.float32) / np.float32(255.0) - MEAN) / STD
w = np.ascontiguousarray(x.transpose(0, 2, 3, 1)).astype("<f4").view("<u4").ravel()
open(sys.argv[3], "w").write("".join(f"{v:08x}\n" for v in w))
r = np.fromfile(D + sys.argv[1], "<u4").reshape(-1, 100)[:n].ravel()
open(sys.argv[4], "w").write("".join(f"{v:08x}\n" for v in r))
print(len(w), "input words,", len(r), "reference words")
