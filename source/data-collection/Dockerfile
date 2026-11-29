# syntax=docker/dockerfile:1
# Build from the repository root:
# docker build -f source/data-collection/Dockerfile -t extdex-collection .
FROM mambaorg/micromamba:2.3.2 AS micromamba
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG DEBIAN_FRONTEND=noninteractive
ARG ISAACLAB_REV=b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8
ARG MAX_JOBS=4
ARG INSTALL_GRASPGENX=0
# Explicit targets let cuRobo compile without a GPU in the Docker builder.
# Ampere / Ada / Hopper. This CUDA 12.6 stack does not target Blackwell.
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git git-lfs ninja-build \
        ffmpeg libgl1 libegl1 libglvnd0 libglx0 libglu1-mesa libvulkan1 \
        libglib2.0-0 libsm6 libice6 libx11-6 libxext6 libxrender1 libxi6 \
        libxrandr2 libxinerama1 libxcursor1 libxkbcommon0 libxt6 libxtst6 \
        libasound2 libnss3 libnspr4 libdbus-1-3 libgomp1 libusb-1.0-0 \
    && git lfs install --system \
    && rm -rf /var/lib/apt/lists/*

COPY --from=micromamba /bin/micromamba /usr/local/bin/micromamba
RUN micromamba create -y -p /opt/isaac-env -c conda-forge python=3.11 pip \
    && micromamba clean --all --yes
ENV PATH="/opt/isaac-env/bin:${PATH}" \
    CUDA_HOME=/usr/local/cuda \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_CONSTRAINT=/opt/extdex-constraints.txt \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
    OMNI_KIT_ALLOW_ROOT=1
COPY source/data-collection/docker/constraints.txt /opt/extdex-constraints.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip 'setuptools<81' wheel toml tomli ninja setuptools-scm pybind11 \
    && python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
        --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install 'isaacsim[all,extscache]==5.1.0' \
        --extra-index-url https://pypi.nvidia.com

RUN git clone https://github.com/isaac-sim/IsaacLab.git /opt/IsaacLab \
    && git -C /opt/IsaacLab checkout "${ISAACLAB_REV}"

# Install the collection dependencies before Isaac Lab: LeRobot 0.3.2 declares
# gymnasium<1, whereas this Isaac Lab revision needs 1.2.1. Only LeRobot's
# dataset export API is used here; Isaac Lab's Gymnasium must win (see README).
COPY source/ExtrinsicDexterity /workspace/extrinsic-dexterity/source/ExtrinsicDexterity
COPY source/data-collection /workspace/extrinsic-dexterity/source/data-collection
WORKDIR /workspace/extrinsic-dexterity/source/data-collection
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -e ../ExtrinsicDexterity -e '.[autonomous]' \
    && python -m pip install -e /opt/IsaacLab/source/isaaclab \
        -e /opt/IsaacLab/source/isaaclab_assets -e /opt/IsaacLab/source/isaaclab_tasks \
    && ln -sfn /opt/IsaacLab/isaaclab.sh isaaclab.sh

RUN git clone --branch v0.7.6 --depth 1 https://github.com/NVlabs/curobo.git .local/curobo
RUN --mount=type=cache,target=/root/.cache/pip \
    MAX_JOBS="${MAX_JOBS}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    python -m pip install --no-build-isolation -e .local/curobo

# Optional GraspGenX inference environment and model downloads.
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "${INSTALL_GRASPGENX}" = "1" ]; then \
        ISAAC_PYTHON=/opt/isaac-env/bin/python GRASPGENX_SKIP_RUNTIME_CHECK=1 \
        bash scripts/autonomous/setup_graspgenx.sh; \
    fi

ENV THROW_PYTHON=/opt/isaac-env/bin/python \
    EXTRINSIC_DEXTERITY_SCENES_DIR=/assets/scenes \
    EXTRINSIC_DEXTERITY_OBJECTS_DIR=/assets/objects \
    EXTRINSIC_DEXTERITY_OBJECTS_NEW_DIR=/assets/objects_new \
    EXTRINSIC_DEXTERITY_DYNAMIC_OBJECTS_DIR=/assets/dynamic_objects \
    ISAACLAB_PATH=/opt/IsaacLab
# PyArrow 26 wheels require NumPy 2 at import time even though pip accepts
# NumPy 1.26. Retain the last compatible wheel for LeRobot's dataset exporter.
RUN --mount=type=cache,target=/root/.cache/pip \
    echo 'pyarrow==25.0.1' >> /opt/extdex-constraints.txt \
    && python -m pip install pyarrow==25.0.1
RUN mkdir -p /assets datasets \
    && python -c "import numpy, torch, gymnasium; from lerobot.datasets.lerobot_dataset import LeRobotDataset; assert numpy.__version__ == '1.26.0'; assert torch.__version__ == '2.7.0+cu126'; assert gymnasium.__version__ == '1.2.1'"

CMD ["bash"]
