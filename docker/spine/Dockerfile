# SPINE Container
# Complete ML stack with PyTorch, MinkowskiEngine, ROOT, and LArCV2
# Extends the larcv2 base image (ROOT + LArCV2)
# Size: ~8-10GB
#
# Features:
# - GPU Support: P100, V100, A100, H100/H200, RTX 20xx/30xx/40xx (compute 6.0-9.0)
# - XRootD client with token authentication for dCache streaming
# - PyTorch 2.5.1, MinkowskiEngine, torch-geometric
# - OpT0Finder flash matching for SBND/ICARUS
# - ROOT 6.30+ and LArCV2 2.3.4

# Allow larcv2 version to be overridden at build time
# Need to use the Ubuntu 22.04 base image to match CUDA 12.1 and PyTorch 2.5.1 requirements
ARG LARCV2_VERSION=2.3.4
FROM --platform=linux/amd64 ghcr.io/deeplearnphysics/larcv2:${LARCV2_VERSION}-ubuntu22.04

LABEL maintainer="DeepLearnPhysics Collaboration <drielsma@stanford.edu>" \
      maintainer.name="DeepLearnPhysics Collaboration" \
      maintainer.email="drielsma@stanford.edu" \
      org.opencontainers.image.vendor="DeepLearnPhysics Collaboration" \
      org.opencontainers.image.ref.name="spine" \
      org.label-schema.vendor="DeepLearnPhysics Collaboration" \
      org.label-schema.name="spine"

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
# - libopenblas-dev: BLAS headers for MinkowskiEngine compilation
# - libhdf5-dev/pkg-config: HDF5 headers/config for building h5py against the
#   same system HDF5 ABI used by LArCV
# - ninja-build: Fast C++ build system for MinkowskiEngine
# - make/g++: Build tools for OpT0Finder
# - xrootd-*: XRootD client with token authentication for dCache streaming
# - vim/nano: Basic in-container editing/debugging tools for tutorials and quick fixes
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libopenblas-dev \
        libhdf5-dev \
        ninja-build \
        pkg-config \
        make \
        g++ \
        xrootd-client \
        xrootd-client-plugins \
        xrootd-scitokens-plugins \
        wget \
        ca-certificates \
        vim \
        nano && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install CUDA 12.1 toolkit (compiler + headers for MinkowskiEngine build)
# Perfect version match with PyTorch 2.5.1+cu121 runtime
RUN wget -qO /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i /tmp/cuda-keyring.deb && \
    rm /tmp/cuda-keyring.deb && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        cuda-nvcc-12-1 \
        cuda-cudart-dev-12-1 \
        cuda-libraries-dev-12-1 \
        cuda-nvtx-12-1 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install PyTorch 2.5.1 for CUDA 12.1 (perfect version match with toolkit)
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1

# Configure CUDA environment
ENV CUDA_HOME=/usr/local/cuda-12.1

# Install torch-geometric ecosystem from pre-built wheels
RUN pip install --no-cache-dir \
    torch-scatter torch-cluster torch-geometric \
    -f https://data.pyg.org/whl/torch-2.5.1+cu121.html

# Build MinkowskiEngine for multiple GPU architectures
# Use a known-good base commit for torch 2.5.1 + CUDA 12.1 compatibility.
# Apply the upstream CUDA 12.x build fix from MinkowskiEngine PR #607 on top.
# During docker build, torch.cuda.is_available() is typically false, so force
# a CUDA build explicitly.
# P100 (6.0), V100 (7.0), A100 (8.0), H100/H200 (9.0), RTX 20xx (7.5), RTX 30xx (8.6), RTX 40xx (8.9)
ARG ME_COMMIT=02fc608bea4c0549b0a7b00ca1bf15dee4a0b228
ARG ME_CUDA12_PR=607
ARG ME_MAX_JOBS=2
ARG TORCH_CUDA_ARCH_LIST="6.0 7.0 7.5 8.0 8.6 8.9 9.0"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
RUN git clone https://github.com/NVIDIA/MinkowskiEngine.git /tmp/MinkowskiEngine && \
    cd /tmp/MinkowskiEngine && \
    git checkout ${ME_COMMIT} && \
    git fetch origin pull/${ME_CUDA12_PR}/head:cuda12-fix && \
    git cherry-pick --no-commit cuda12-fix && \
    #sed -i 's/auto __raw = __to_address(__r.get());/auto __raw = std::__to_address(__r.get());/' /usr/include/c++/$(g++ -dumpversion | cut -d. -f1)/bits/shared_ptr_base.h && \
    MAX_JOBS=${ME_MAX_JOBS} PIP_BREAK_SYSTEM_PACKAGES=1 python setup.py install --blas=openblas --force_cuda && \
    cd / && \
    rm -rf /tmp/MinkowskiEngine

# Install SPINE build dependencies.
RUN pip install --no-cache-dir "setuptools>=65.0,<70.0" wheel "build>=0.8.0"

# Build h5py against the system HDF5 library used by LArCV while preserving the
# existing NumPy/OpenBLAS stack used by MinkowskiEngine.
RUN HDF5_DIR=/usr/lib/x86_64-linux-gnu/hdf5/serial \
    pip install --no-cache-dir --no-binary=h5py --no-deps --force-reinstall \
    "h5py>=3.1.0"

# Install notebook tooling for tutorials and lightweight in-container analysis.
# - jupyterlab: Modern notebook/lab interface
# - notebook: Classic notebook UI and `jupyter notebook` command
# - tensorboard: Scalar monitoring for SPINE training jobs
RUN pip install --no-cache-dir \
    jupyterlab \
    notebook \
    "tensorboard>=2.10.0"

# Build OpT0Finder for likelihood-based flash matching. Pin both the release
# tag and resolved commit so rebuilds do not silently move if a tag is updated.
ARG OPT0FINDER_REF=v1.0.1
ARG OPT0FINDER_COMMIT=0f9551aac50b5463617969f703cf9e30c976b75a
ARG OPT0FINDER_MAX_JOBS=2
ENV SPINE_RUNTIME_DIR=/opt/spine \
    ROOTSYS=/opt/root \
    LARCV_BASEDIR=/app/larcv2 \
    LARCV_LIBDIR=/app/larcv2/build/lib \
    LARCV_PYTHONDIR=/app/larcv2/python \
    FMATCH_BASEDIR=/opt/OpT0Finder \
    FMATCH_BUILDDIR=/opt/OpT0Finder/build \
    FMATCH_LIBDIR=/opt/OpT0Finder/build/lib \
    FMATCH_INCDIR=/opt/OpT0Finder/build/include \
    FMATCH_BINDIR=/opt/OpT0Finder/build/bin \
    FMATCH_DATADIR=/opt/OpT0Finder/dat \
    LD_LIBRARY_PATH=/opt/root/lib:/app/larcv2/build/lib:/opt/OpT0Finder/build/lib:${LD_LIBRARY_PATH} \
    PYTHONPATH=/app/larcv2/python:/opt/OpT0Finder/python:/opt/root/lib:${PYTHONPATH} \
    PATH=/opt/root/bin:/opt/OpT0Finder/bin:/opt/OpT0Finder/build/bin:${PATH}
RUN git clone https://github.com/DeepLearnPhysics/OpT0Finder.git ${FMATCH_BASEDIR} && \
    cd ${FMATCH_BASEDIR} && \
    git checkout ${OPT0FINDER_REF} && \
    test "$(git rev-parse HEAD)" = "${OPT0FINDER_COMMIT}" && \
    bash -lc "source ./configure.sh && make -j${OPT0FINDER_MAX_JOBS}"

COPY docker/spine/setup.sh docker/spine/check-env.sh /opt/spine/
RUN chmod 755 /opt/spine/setup.sh /opt/spine/check-env.sh

# Make ROOT/LArCV/OpT0Finder imports survive user-provided PYTHONPATH overrides,
# such as `-e PYTHONPATH=/workspace/src` for editable notebook sessions.
RUN python -c "import site; print('\n'.join(site.getsitepackages()))" | \
    head -n 1 | \
    xargs -I{} sh -c "printf '%s\n' \
        /app/larcv2/python \
        /opt/OpT0Finder/python \
        /opt/root/lib \
        > {}/spine-container-paths.pth"
RUN python -c "from flashmatch import flashmatch; print('OpT0Finder import ok')"

# ICARUS PhotonLibrary artifact used by the OpT0Finder likelihood flash-matching
# configuration. Keep the binary outside this git repository. The URL/checksum
# are build args so they can be updated without editing the build logic:
#   --build-arg ICARUS_PHOTONLIB_URL=...
#   --build-arg ICARUS_PHOTONLIB_SHA256=...
ARG ICARUS_PHOTONLIB_URL=https://s3df.slac.stanford.edu/data/neutrino/OpT0Finder/dat/PhotonLibrary-20201209.root
ARG ICARUS_PHOTONLIB_SHA256=9047b736467a04866751810a2648c5b8b73d7647b86b401010f65c4d3325c610
ARG ICARUS_PHOTONLIB_PATH=/opt/OpT0Finder/dat/PhotonLibrary-20201209.root
ENV ICARUS_PHOTONLIB_PATH=${ICARUS_PHOTONLIB_PATH}
RUN wget -O "${ICARUS_PHOTONLIB_PATH}" "${ICARUS_PHOTONLIB_URL}" && \
    if [ -n "${ICARUS_PHOTONLIB_SHA256}" ]; then \
        echo "${ICARUS_PHOTONLIB_SHA256}  ${ICARUS_PHOTONLIB_PATH}" | sha256sum -c -; \
    else \
        echo "WARNING: ICARUS_PHOTONLIB_SHA256 was not set; photon library is unverified."; \
    fi

# Optional sparse backend. Keep the matching cumm variant and ME installed together.
RUN pip install --no-cache-dir spconv-cu124==2.3.8 cumm-cu124==0.7.11 && \
    python -c "import spconv.pytorch, MinkowskiEngine"

# Copy SPINE project files late so routine SPINE source changes do not force
# rebuilds of the more stable notebook and flash-matching layers above.
COPY pyproject.toml MANIFEST.in README.md ./
COPY src/ ./src/

# Install SPINE with the optional visualization stack. The compiled model
# dependencies are installed explicitly above to keep their versions aligned.
RUN pip install --no-cache-dir --no-build-isolation .[viz]

# Verify that the default container environment and the explicit fallback setup
# recipe both provide the compiled dependency imports SPINE needs at runtime.
RUN python -c "import ROOT, larcv, spine; from torch.utils.tensorboard import SummaryWriter; print('container runtime imports ok')"
RUN /opt/spine/check-env.sh
RUN env -u ROOTSYS -u LARCV_BASEDIR -u LARCV_BUILDDIR -u LARCV_LIBDIR \
    -u LARCV_PYTHONDIR -u LARCV_INCDIR -u LARCV_BINDIR -u LARCV_COREDIR \
    -u LARCV_APPDIR -u LARCV_NUMPY -u LARCV_OPENCV -u LARCV_ROOT6 \
    -u PYTHONPATH -u LD_LIBRARY_PATH bash -lc \
    "source /opt/spine/setup.sh && /opt/spine/check-env.sh"

# Set working directory for user data
WORKDIR /workspace

# Default command shows help. Without an ENTRYPOINT, arguments passed to
# `docker run` replace this CMD rather than being appended to `spine`.
# Examples:
# docker run --rm spine:latest                           -> spine --help
# docker run --rm -it spine:latest bash                  -> interactive shell
# docker run --rm spine:latest python script.py          -> run Python directly
# docker run --rm spine:latest spine --config cfg.yaml   -> run SPINE CLI
CMD ["spine", "--help"]
