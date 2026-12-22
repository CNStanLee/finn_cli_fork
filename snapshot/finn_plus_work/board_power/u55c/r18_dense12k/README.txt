r18_dense12k: ResNet-18 W3A3 CIFAR-100, dense FINN+ baseline, 12k FPS target, the counterpart of r18_lr12k; same integer network as r18_finn of 2026-12-10
Platform xilinx_u55c_gen3x16_xdma_3_202210_1 (shell xdma_base_3), kernel clock 200 MHz unless the xclbin says otherwise.
Kernels: StreamingDataflowPartition_0 (input DMA), StreamingDataflowPartition_2 (output DMA), StreamingDataflowPartition_1 (the network).
The archive does not hold the test images: copy cifar100_test_labels.bin, cifar100_test_nhwc_f32.sha256 and cifar100_test_u8.bin from
r18_lr12k/ into r18_dense12k/, then sha256sum -c SHA256SUMS.
Run: ./run.sh under the U55C lock, with the card power sampled from before the load to after DONE.  Same day baselines: r18_null (needed) and, if
there is time, r18_lr12k, with 180 s idle between the runs, as on 2026-12-21.
Expected: about 11,000 frames/s, top-1 70.84 %, 0 mismatches, about 30 W more than the null design (Vivado estimate 30.8 W in total).
Reference: expected_f32.bin (see reference.txt).  Made 2026-12-22T07:12:31Z on the build machine by board_power/u55c/scripts/make_dense12k.sh.
