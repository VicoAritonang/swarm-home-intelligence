# HIL world image: the JAX simulator running real_home_v1 in real time (docs/16 §8).
# Same two-stage layout as runtime.Dockerfile (offline rebuild: --build-arg BASE=homeswarm-sim-deps:latest).
ARG BASE=deps
FROM python:3.12-slim AS deps
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=1
RUN pip install "numpy>=1.26" "pyyaml>=6" "msgpack>=1" "paho-mqtt>=2" "jax[cpu]>=0.4.35" "scipy>=1.13" hatchling

FROM ${BASE} AS app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY homeswarm ./homeswarm
COPY configs ./configs
COPY data/processed ./data/processed
COPY data/weather ./data/weather
RUN pip install --no-deps --no-build-isolation -e .
