# Edge runtime image: compute peers, virtual ESP32 nodes, Tuya device emulators, dashboard.
# Multi-arch friendly (amd64 / arm64 for Raspberry Pi): no JAX / PyTorch here (docs/07 §1).
#
# Two stages so the sandbox can be rebuilt offline: `deps` (apt + pip, needs internet) is tagged
# homeswarm-runtime-deps:latest by scripts/windows/prepare-offline.ps1; rebuilding with
# --build-arg BASE=homeswarm-runtime-deps:latest only re-copies the code (no network).
ARG BASE=deps
FROM python:3.12-slim AS deps
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 iptables && rm -rf /var/lib/apt/lists/*
RUN pip install "numpy>=1.26" "pyyaml>=6" "msgpack>=1" "paho-mqtt>=2" "tinytuya>=1.15" "cryptography>=42" \
    "eclipse-zenoh>=1.0" "fastapi>=0.110" "uvicorn>=0.29" hatchling

FROM ${BASE} AS app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY homeswarm ./homeswarm
COPY configs ./configs
COPY dashboard ./dashboard
RUN pip install --no-deps --no-build-isolation -e .
