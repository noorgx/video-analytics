# Build on Ubuntu 24.04: the prebuilt ONNX Runtime needs glibc >= 2.38 and its CUDA provider CUDA 13; the binary must run on the
# CUDA runtime image (also Ubuntu 24.04).
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates build-essential pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.100.0
ENV PATH=/root/.cargo/bin:$PATH
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/root/.cargo/registry --mount=type=cache,target=/src/target \
    cargo build --release --locked && mkdir -p /out && cp target/release/infer target/release/*.so /out/

FROM nvidia/cuda:13.0.3-cudnn-runtime-ubuntu24.04
COPY --from=build /out/ /usr/local/bin/
ENV LD_LIBRARY_PATH=/usr/local/bin
# ONNX Runtime loads its provider libraries from the working directory; its CUDA provider needs CUDA 13.
WORKDIR /usr/local/bin
EXPOSE 8090
CMD ["infer"]
