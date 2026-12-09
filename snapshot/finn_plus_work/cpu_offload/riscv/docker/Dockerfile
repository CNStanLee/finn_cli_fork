# RISC-V soft-core offload experiment (HiPEAC, 2026-12-09): bare-metal RV32 toolchain and RTL simulators
FROM debian:trixie
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends gcc-riscv64-unknown-elf picolibc-riscv64-unknown-elf \
    binutils-riscv64-unknown-elf verilator iverilog make python3 git ca-certificates g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /work
