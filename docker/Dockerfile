# FCalibNet training / data-prep image. Build context is the repo root:
#   docker compose -f docker/docker-compose.yml build   (or: make build)
# PyTorch 2.1 + CUDA 12.1 supports the Maxwell (sm_52) and Pascal (sm_61) GPUs this
# project runs on; newer PyTorch builds have dropped them.
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt .
RUN pip install -r requirements.txt

# CUDA extensions are compiled for these GPU architectures (5.2 = GTX TITAN X, 6.1 = TITAN X Pascal)
ARG TORCH_CUDA_ARCH_LIST="5.2;6.1;7.0;7.5;8.0;8.6;8.9+PTX"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}

# Chamfer distance CUDA op used by the loss (pre-built so it is not JIT-compiled on every start)
# and the 3D U-Net package imported by model/featureAnalysis.py
COPY src/external/Chamfer3D /tmp/build/Chamfer3D
COPY src/external/UNet3D /tmp/build/UNet3D
RUN pip install --no-build-isolation /tmp/build/Chamfer3D \
    && pip install --no-deps /tmp/build/UNet3D \
    && rm -rf /tmp/build

# Waymo indexing needs TensorFlow + the Waymo SDK (large, so off by default):
#   docker compose -f docker/docker-compose.yml build --build-arg INSTALL_WAYMO=true
ARG INSTALL_WAYMO=false
RUN if [ "$INSTALL_WAYMO" = "true" ]; then pip install waymo-open-dataset-tf-2-12-0==1.6.4; fi

# Code is baked in so the image runs on its own; docker-compose bind-mounts the
# repo over it for development.
COPY . /workspace

CMD ["python", "src/fcalibnet.py"]
