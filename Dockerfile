FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    FRAUD_PROJECT_ROOT=/app

# libgomp is LightGBM's OpenMP runtime; nothing else is needed at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer first so code changes do not reinstall the world.
COPY pyproject.toml README.md ./
RUN mkdir -p src/core src/data src/bus src/simulator src/features src/training \
             src/serving src/policy src/monitoring src/backtest \
    && for pkg in core data bus simulator features training serving policy monitoring backtest; do \
         touch src/$pkg/__init__.py; done \
    && uv pip install --system --no-cache .

COPY src ./src
COPY configs ./configs
COPY dashboards ./dashboards
COPY Makefile ./

RUN mkdir -p artifacts data reports

EXPOSE 8080 8501
CMD ["python", "-m", "serving.app"]
