# syntax=docker/dockerfile:1
#
# Mishkat container image.
#
# Two stages, for one reason: the web build needs Node and 300 MB of node_modules, and
# the runtime does not. The final image carries the compiled static assets and no
# JavaScript toolchain at all.
#
# Note on scope: this image runs the API and serves the built frontend. It does NOT
# contain Ollama or any model weights — those are a separate service (see
# docker-compose.yml) and a mounted cache, because baking a 4.7 GB model into an image
# makes it unpushable and unversionable.

# ---------------------------------------------------------------- stage 1: web build
FROM node:20-slim AS web
WORKDIR /build

COPY web/package.json web/package-lock.json* ./
# `npm ci` when there is a lockfile, `npm install` when there is not, so the image builds
# before the frontend has ever been installed locally.
RUN --mount=type=cache,target=/root/.npm \
    if [ -f package-lock.json ]; then npm ci --no-fund --no-audit; \
    else npm install --no-fund --no-audit; fi

COPY web/ ./
RUN npm run build

# ------------------------------------------------------------------ stage 2: runtime
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    MISHKAT_API_HOST=0.0.0.0 \
    MISHKAT_MODELS_DIR=/models \
    MISHKAT_DATA_DIR=/data

# tesseract + the Arabic language pack are what make the OCR path work at all;
# ffmpeg is what faster-whisper decodes audio with. Neither has a pure-Python substitute.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng \
        ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first, so a source change does not invalidate the dependency layer.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --all-extras

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY sample_docs/ ./sample_docs/
COPY evals/ ./evals/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --all-extras

COPY --from=web /build/dist ./web/dist

RUN useradd --create-home --uid 10001 mishkat \
    && mkdir -p /data /models \
    && chown -R mishkat:mishkat /app /data /models
USER mishkat

VOLUME ["/data", "/models"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "mishkat.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
