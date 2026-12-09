#!/bin/bash
# Run a command in the original-FINN docker image (upstream Xilinx/finn 5c6d9b50), with the same
# environment run-docker.sh sets up (FINN_ROOT, FINN_BUILD_DIR, OHMYXILINX, NUM_DEFAULT_WORKERS,
# Vivado/HLS paths, LD_PRELOAD and XILINX_LOCAL_USER_DATA workarounds), but no image build, no GPU,
# no Vitis/XRT, the container itself limited to cores 6-17 and <mem>G, every process niced.
# usage: run_docker.sh <container-name> <mem-GB> <num-workers> <build-dir> <cmd...>
set -e
name="$1"; mem="$2"; workers="$3"; builddir="$4"; shift 4
W=/mnt/data6/finn_plus_work/orig_finn_r18
FINN_ROOT=$W/finn
mkdir -p "$builddir"
exec docker run --rm --init --name "$name" --network host \
  --cpuset-cpus 6-17 --memory "${mem}g" --memory-swap "${mem}g" \
  -e SHELL=/bin/bash -w "$W" \
  -v "$W:$W" \
  -e FINN_BUILD_DIR="$builddir" -e FINN_ROOT="$FINN_ROOT" -e LOCALHOST_URL=localhost \
  -e OHMYXILINX="$FINN_ROOT/deps/oh-my-xilinx" -e NUM_DEFAULT_WORKERS="$workers" \
  -e LD_PRELOAD=/lib/x86_64-linux-gnu/libudev.so.1 -e XILINX_LOCAL_USER_DATA=no \
  -v /etc/group:/etc/group:ro -v /etc/passwd:/etc/passwd:ro \
  --user "$(id -u):$(id -g)" \
  -v /tools/Xilinx:/tools/Xilinx:ro \
  -e XILINX_VIVADO=/tools/Xilinx/Vivado/2022.2 -e VIVADO_PATH=/tools/Xilinx/Vivado/2022.2 \
  -e HLS_PATH=/tools/Xilinx/Vitis_HLS/2022.2 \
  -v "$HOME/.Xilinx:$HOME/.Xilinx:ro" -e XILINXD_LICENSE_FILE="$HOME/.Xilinx" \
  finn_orig_r18:5c6d9b50 nice -n 19 "$@"
