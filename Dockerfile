# Build from the repository root on Linux x86-64.
ARG RUST_IMAGE=rust:1.94.0-slim-bookworm
FROM ${RUST_IMAGE} AS rust

FROM nvidia/cuda:12.8.1-base-ubuntu24.04 AS runtime
# AOT compiles guest assembly with GCC. The CUDA backend compiles gates with NVRTC.
RUN apt-get update && apt-get install -y --no-install-recommends \
        cuda-nvrtc-12-8 gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

FROM runtime AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git libclang-dev \
        cuda-cccl-12-8 cuda-cudart-dev-12-8 cuda-driver-dev-12-8 \
        cuda-nvcc-12-8 cuda-nvrtc-dev-12-8 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    RUSTUP_TOOLCHAIN=1.94.0 \
    PATH=/usr/local/cargo/bin:${PATH} \
    CUDA_HOME=/usr/local/cuda
ARG CUDA_ARCH=120
WORKDIR /src
COPY . .
RUN cmake -S crates/runtime/aot/native -B /tmp/rv2x86 -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /tmp/rv2x86 --parallel \
    && cmake --install /tmp/rv2x86
# Link against the CUDA driver stub at build time. The host supplies the driver at runtime.
RUN LIBRARY_PATH="$CUDA_HOME/lib64/stubs" cargo build --release --locked \
        -p zkdtvm-cli -p zkdtvm-verify --no-default-features --features zkdtvm-cli/cuda

FROM runtime
COPY --from=build /usr/local/bin/rv2x86 /src/target/release/zkdtvm /src/target/release/zkdtvm-verify /usr/local/bin/
COPY LICENSE-MIT LICENSE-APACHE /usr/local/share/doc/zkdtvm/
WORKDIR /work
ENTRYPOINT ["zkdtvm"]
CMD ["--help"]
