#------------------------------------------------------------------------------
# Ambiente dos experimentos do TCC (PASTIS — refinamento de máscaras de parcelas)
#
# Baseado em https://github.com/dconsorte/pytorch-tensorflow-gpu (MIT, Dennis
# Consorte; ver LICENSE.pytorch-tensorflow-gpu): Ubuntu 24.04 + CUDA 12.8 +
# Python 3.11 + PyTorch nightly cu128, necessário para GPUs Blackwell (sm_120,
# ex.: RTX 5060/5090).
#
# Diferenças em relação ao original:
#   - versões de PyTorch e de todos os pacotes fixadas (pip freeze da imagem real);
#   - TensorFlow nightly removido (não é usado pelo código);
#   - dependências extras do projeto incluídas (requirements.extra.txt).
#
# Build (a partir da raiz do repositório):
#   docker build -t pytorch-tensorflow-gpu:latest -f docker/Dockerfile docker/
# (os launch.sh das campanhas usam esse nome de imagem)
#
# Os wheels nightly do PyTorch são removidos do índice com o tempo. Em
# 2026-11-30 o torch 2.12.0.dev20260407 já não estava no índice cu128; o mais
# próximo disponível era o dev20260408 (torchvision/torchaudio dev20260407 ainda
# disponíveis). Nesse caso:
#   docker build -t pytorch-tensorflow-gpu:latest -f docker/Dockerfile \
#     --build-arg TORCH_VERSION=2.12.0.dev20260408+cu128 docker/
# Versões exatas usadas nos experimentos: docker/pip-freeze-original.txt.
#------------------------------------------------------------------------------

FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/nightly/cu128/
ARG TORCH_VERSION=2.12.0.dev20260407+cu128
ARG TORCHVISION_VERSION=0.27.0.dev20260407+cu128
ARG TORCHAUDIO_VERSION=2.11.0.dev20260407+cu128

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update --fix-missing && \
    apt-get install -y --no-install-recommends \
        software-properties-common gpg-agent ca-certificates wget curl git lsb-release && \
    add-apt-repository ppa:deadsnakes/ppa -y && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
        build-essential pkg-config libopenblas-dev libjpeg-dev libpng-dev libhdf5-dev \
        libgl1 libglib2.0-0 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv \
    CUDA_HOME=/usr/local/cuda-12.8
ENV PATH=/opt/venv/bin:${CUDA_HOME}/bin:${PATH} \
    LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# PyTorch nightly com CUDA 12.8 (suporte a Blackwell).
# torchvision/torchaudio entram com --no-deps porque cada nightly exige o torch
# do mesmo dia; isso permite combinar datas vizinhas quando a original sumiu.
RUN pip install --no-cache-dir --pre "torch==${TORCH_VERSION}" \
        --index-url "${TORCH_INDEX_URL}" && \
    pip install --no-cache-dir --pre --no-deps \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        --index-url "${TORCH_INDEX_URL}"

# Demais pacotes, com as versões exatas da imagem usada nos experimentos
COPY requirements.lock.txt requirements.extra.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.lock.txt -r /tmp/requirements.extra.txt

# FastGeodis (SAMRefiner) compila extensões contra o torch instalado
RUN pip install --no-cache-dir --no-build-isolation FastGeodis==1.0.5

WORKDIR /workspace

CMD ["bash"]
