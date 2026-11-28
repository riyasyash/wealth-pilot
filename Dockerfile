FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WEALTHPILOT_RUNTIME_DIR=/app/data/wealthpilot/runtime \
    WEALTHPILOT_QDRANT_PATH=/app/data/wealthpilot/runtime/qdrant

WORKDIR /app

# ONNX Runtime (used by FastEmbed) requires the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY . .

# Keep writable state separate from the immutable application source.
RUN useradd --create-home --uid 10001 wealthpilot \
    && mkdir -p /app/data/wealthpilot/runtime \
    && chown -R wealthpilot:wealthpilot /app

USER wealthpilot

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

ENTRYPOINT ["python", "-m", "scripts.docker_entrypoint"]
