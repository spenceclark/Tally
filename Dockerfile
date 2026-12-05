# syntax=docker/dockerfile:1
#
# Tally: the agents, the FastAPI app and the chat page, with every dependency (Monty's sandbox
# runtime, DBOS, Logfire, ...) installed from uv.lock.
#
#   docker build -t tally .
#   docker run -p 8000:8000 -e ANTHROPIC_API_KEY -e LOGFIRE_TOKEN -v tally-data:/data tally
#
# Secrets are never baked in: pass them at run time (.env is in .dockerignore).

ARG PYTHON_VERSION=3.14

# ------------------------------------------------------------------ build: a venv from uv.lock
FROM python:${PYTHON_VERSION}-slim-bookworm AS build

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, in their own layer: it's rebuilt only when uv.lock changes, not on
# every code change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# Then Tally itself. --no-editable installs it into the venv (static/index.html included), so
# the runtime image needs the venv and nothing else.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ------------------------------------------------------------------ runtime: the venv, no build tools
FROM python:${PYTHON_VERSION}-slim-bookworm

RUN useradd --create-home --uid 1000 tally \
    && mkdir /data \
    && chown tally:tally /data

# Same base image as the build stage, so the venv's interpreter path is the same here.
COPY --from=build --chown=tally:tally /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TALLY_DATA_DIR=/data

# The conversation store and the DBOS journal (both SQLite). Mount a volume to keep them.
VOLUME /data

USER tally
WORKDIR /app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]

# 0.0.0.0, not the CLI's default 127.0.0.1: inside a container, localhost isn't reachable
# from outside.
CMD ["tally", "serve", "--host", "0.0.0.0", "--port", "8000"]
