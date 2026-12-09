#!/bin/bash
# Build the FINN docker image of upstream Xilinx/finn 5c6d9b50 (the base of the fork used for the
# Nov 2025 ResNet-50 builds), with the repo's own docker/Dockerfile.finn. XRT is skipped (not needed
# for OOC synthesis). Legacy builder so that --cpuset-cpus/--memory are honoured.
set -e
cd /mnt/data6/finn_plus_work/orig_finn_r18/finn
export DOCKER_BUILDKIT=0
docker build -f docker/Dockerfile.finn \
  --cpuset-cpus 6-17 --memory 12g --memory-swap 12g \
  --build-arg XRT_DEB_VERSION=xrt_202220.2.14.354_22.04-amd64-xrt \
  --build-arg SKIP_XRT=1 \
  --tag=finn_orig_r18:5c6d9b50 .
