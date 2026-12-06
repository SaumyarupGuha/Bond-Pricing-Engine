# syntax=docker/dockerfile:1
#
#   docker build -t bondengine .            # runtime image (last stage = default)
#   docker run --rm bondengine              # end-to-end demo on the sample data
#   docker build --target test -t bondengine-test . && docker run --rm bondengine-test
#
# Reproducibility: base images pinned by digest, Python deps installed with
# `uv sync --frozen` from uv.lock (exact versions + hashes), and the Numba
# kernels JIT-compiled at BUILD time into an on-disk cache, so `docker run`
# starts pricing immediately instead of spending ~30 s compiling.

FROM ghcr.io/astral-sh/uv:0.11.16@sha256:440fd6477af86a2f1b38080c539f1672cd22acb1b1a47e321dba5158ab08864d AS uv

# ------------------------------------------------------------------ base
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    NUMBA_CACHE_DIR=/app/.numba_cache \
    PATH=/app/.venv/bin:$PATH
RUN useradd --create-home --uid 10001 app && mkdir /app && chown app:app /app
WORKDIR /app
USER app

# dependencies first: this layer is reused while only source code changes
COPY --chown=app:app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY --chown=app:app README.md ./
COPY --chown=app:app src ./src
RUN uv sync --frozen --no-dev
COPY --chown=app:app data ./data
# Compile every kernel once and cache it.  The cache directory is made
# world-writable so the image also works with `docker run --user <uid>`.
RUN bondengine warmup && chmod -R a+rwX /app/.numba_cache

# ------------------------------------------------------------------ test
FROM base AS test
RUN uv sync --frozen
COPY --chown=app:app tests ./tests
CMD ["pytest", "-q"]

# ------------------------------------------------------------------ runtime
FROM base AS runtime
EXPOSE 8000
ENTRYPOINT ["bondengine"]
CMD ["demo", "--out", "/app/out"]
