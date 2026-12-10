r18_ours: ResNet-18 W3A3 CIFAR-100, Ours (folded 1:4), paper_builds/r18_1of4_ft
Platform xilinx_u55c_gen3x16_xdma_3_202210_1 (shell xdma_base_3), kernel clock 200 MHz unless the xclbin says otherwise.
Kernels: StreamingDataflowPartition_0 (input DMA), StreamingDataflowPartition_2 (output DMA), StreamingDataflowPartition_1 (the network).
Run: ./run.sh under the U55C lock, with the card power sampled from before the load to after DONE.
Pre-check without the card: ./run.sh --selfcheck
Stimulus: the 10000 CIFAR-100 test images (cifar100_test_u8.bin), normalised by host.py; the SHA-256 of the resulting
float32 stream is checked against the build machine's. Reference: expected_f32.bin (see reference.txt).
Made 2026-12-10T06:40:43Z on the build machine by board_power/u55c/scripts/make_pkg.sh.
