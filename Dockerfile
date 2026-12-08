# syntax=docker/dockerfile:1
# One image for the three roles: `iad train` (one-shot), `iad serve` (API) and
# `iad dashboard` (Streamlit). CPU-only PyTorch keeps it ~1 GB smaller than the CUDA build.

# ----------------------------------------------------------------------------- build
FROM python:3.12-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Torch first, from the CPU index, so the project install below reuses it.
ARG TORCH_VERSION=2.15.0
RUN pip install --upgrade pip \
    && pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

# --------------------------------------------------------------------------- runtime
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="industrial-anomaly-detector" \
      org.opencontainers.image.description="Anomaly detection for industrial IoT sensor streams" \
      org.opencontainers.image.licenses="MIT"

RUN groupadd --system --gid 10001 iad \
    && useradd --system --uid 10001 --gid iad --create-home --home-dir /home/iad iad

COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    IAD_DATA_DIR=/app/data \
    IAD_RUNS_DIR=/app/runs \
    IAD_MODELS_DIR=/app/models \
    IAD_LEADERBOARD_FILE=/app/docs/results/leaderboard.json

WORKDIR /app
# Experiment configs (for `iad train`) and the committed results the dashboard shows.
COPY configs ./configs
COPY docs/results ./docs/results
RUN mkdir -p data runs models && chown -R iad:iad data runs models

USER iad
EXPOSE 8000 8501
CMD ["iad", "serve", "--host", "0.0.0.0", "--port", "8000"]
