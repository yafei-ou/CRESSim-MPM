# CRESSim-MPM (IROS 2025): headless replication, needs an NVIDIA GPU.
#
#   docker build -t cressim:demo .
#   docker run --rm --gpus all cressim:demo
#
# Default command: Fig. 3 of the paper (time per step against particles, with the
# release closest to the paper, v1.0.1, and with this checkout) and headless checks
# of contact, cutting, suturing geometries and conservation laws.
#   ... run_upstream.sh          the authors' tests and examples (virtual display)
#   -e MODE=fast                 checks only, no timing
#   -e REPEATS=3                 median of three timing runs instead of one
#   -e STRICT=1                  the exit code asks for all criteria
#   -e OUT_DIR=/out -v dir:/out  keep the output files (dir writable for uid 1000)
# Build argument CUDA_ARCHS: GPU generations to compile for (default 86, RTX 30;
# newer cards work through the embedded PTX; e.g. "75;86;89" for more).
FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git libeigen3-dev libglfw3-dev \
        cuda-cudart-dev-12-4 cuda-nvcc-12-4 \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda-12.4/bin:$PATH
ARG CUDA_ARCHS=86
ARG JOBS=2
ARG PAPER_COMMIT=59a54260896fc7516ff7bd858e057f8565e1e4e4

# Paper version (v1.0.1, one day after arXiv v3): library only.
RUN git clone https://github.com/yafei-ou/CRESSim-MPM.git /src/v1 \
    && git -C /src/v1 checkout -q "$PAPER_COMMIT" \
    && cmake -S /src/v1 -B /build/v1 -DCMAKE_BUILD_TYPE=Release -DENABLE_EXAMPLES=OFF \
        -DENABLE_TESTS=OFF "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS" \
    && cmake --build /build/v1 -j "$JOBS"

COPY CMakeLists.txt /src/head/
COPY assets /src/head/assets
COPY c_api /src/head/c_api
COPY cmake /src/head/cmake
COPY examples /src/head/examples
COPY extern /src/head/extern
COPY include /src/head/include
COPY src /src/head/src
COPY tests /src/head/tests
COPY tools /src/head/tools
RUN cmake -S /src/head -B /build/head -DCMAKE_BUILD_TYPE=Release -DENABLE_EXAMPLES=ON \
        -DENABLE_TESTS=ON "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS" \
    && cmake --build /build/head -j "$JOBS"

# Copy with the four small patches of docker/patches, used only for comparison. Each one
# also applies alone (git apply docker/patches/<name>.patch); --build-arg PATCH=<name>
# builds the comparison with only that one. PB-MPM is not changed.
ARG PATCH=*
COPY docker/patches /patches
RUN cp -r /src/head /src/fixed \
    && for p in /patches/$PATCH.patch; do patch -d /src/fixed -p1 < "$p" || exit 1; done \
    && cmake -S /src/fixed -B /build/fixed -DCMAKE_BUILD_TYPE=Release -DENABLE_EXAMPLES=OFF \
        -DENABLE_TESTS=OFF "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS" \
    && cmake --build /build/fixed -j "$JOBS"

COPY docker/fig3_bench.cpp docker/checks.cpp /demo/
RUN set -e; mkdir -p /out/bin; \
    compile() { \
        tree=$1; src=$2; out=$3; shift 3; inc=""; \
        for d in include include/core include/math include/solver include/utils include/engine \
                 include/geometry_utils src/core src/solver src/engine src/utils tools; do \
            inc="$inc -I/src/$tree/$d"; done; \
        g++ -std=c++17 -O2 -DNDEBUG -DCR_ENABLE_DEBUG_LOGGER -DCRMPM_ENGINE_STATIC "$@" $inc \
            -I/usr/local/cuda-12.4/include -I/usr/include/eigen3 "/demo/$src" -o "/out/bin/$out" \
            "/build/$tree/bin/libcrmpm_engine.a" \
            -L/usr/local/cuda-12.4/lib64 -lcudart_static -ldl -lrt -lpthread; \
    }; \
    compile v1 fig3_bench.cpp fig3_bench_v1 -DCRESSIM_V1; \
    compile head fig3_bench.cpp fig3_bench; \
    compile head checks.cpp checks; \
    compile fixed checks.cpp checks_fixed; \
    find /build/head/bin -maxdepth 1 -type f -perm -u+x ! -name '*.so*' -exec cp {} /out/bin/ \; ; \
    mkdir /out/lib; find /build/head -name 'libcrmpm_c_api.so*' -exec cp -P {} /out/lib/ \;

FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        imagemagick libgl1 libgl1-mesa-dri libglfw3 python3 xdotool xvfb \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 demo
COPY --from=build /out/bin /usr/local/bin
COPY --from=build /out/lib /usr/local/lib
COPY assets /opt/cressim/assets
COPY docker/evaluate_fig3.py docker/run_demo.sh docker/run_upstream.sh /opt/cressim/
RUN ln -s /opt/cressim/run_demo.sh /opt/cressim/run_upstream.sh /usr/local/bin/ && ldconfig
USER demo
WORKDIR /home/demo
CMD ["run_demo.sh"]
