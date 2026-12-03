# TowerSwarm Lab (docs/23): FastAPI + static UI + live what-if simulation (JAX CPU).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 JAX_PLATFORMS=cpu
RUN pip install "numpy>=1.26" "pyyaml>=6" "msgpack>=1" "jax[cpu]>=0.4.35" "optax>=0.2.3" "scipy>=1.13" \
    "fastapi>=0.110" "uvicorn>=0.29" hatchling editables
WORKDIR /app
COPY pyproject.toml README.md ./
COPY homeswarm ./homeswarm
COPY configs ./configs
COPY data/processed/comfortnet.npz ./data/processed/comfortnet.npz
COPY data/weather ./data/weather
COPY lab ./lab
RUN pip install --no-deps --no-build-isolation -e .
EXPOSE 8090
CMD ["python", "-m", "uvicorn", "lab.app:app", "--host", "0.0.0.0", "--port", "8090"]
