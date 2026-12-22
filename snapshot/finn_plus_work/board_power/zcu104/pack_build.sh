#!/bin/bash
# Copyright (C) 2026, Changhong Li
# SPDX-License-Identifier: BSD-3-Clause
# 2026-12-22: the Vivado projects of the ZCU104 harness (measurements finished, bitstreams are in bundles/ and designs/) into one archive; the folder goes only after the archive has been compared with it file by file.
set -euo pipefail; cd /mnt/data6/finn_plus_work/board_power/zcu104
tar -I 'zstd -T2 -12' -cf build.tar.zst build; tar -I zstd -df build.tar.zst > pack_build.diff 2>&1 || { echo "different, folder kept"; exit 1; }
[ -s pack_build.diff ] && { echo "differences listed, folder kept"; exit 1; }
a=$(tar -I zstd -tf build.tar.zst | wc -l); b=$(find build | wc -l); echo "$a entries in the archive, $b in the folder"; [ "$a" = "$b" ] || exit 1
rm -rf /mnt/data6/finn_plus_work/board_power/zcu104/build; echo "packed $(ls -la build.tar.zst | awk '{print $5/1e9}') GB, folder removed $(date '+%F %T')"
