# CPU-only image of project1 (Refs #38): the default dependency group from uv.lock, no torch,
# no dl group, no dev group, no dataset. Runs the `p1` CLI over mounted reports/runs/mlruns.
#   docker build -t project1-app .
#   docker compose run --rm app p1 leaderboard
FROM python:3.12-slim

# uv, the same version as the lockfile was made with (pinned image tag)
COPY --from=ghcr.io/astral-sh/uv:0.11.12 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUTF8=1

WORKDIR /app

# 1) third-party packages only, exactly as locked (cached layer)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# 2) the project itself and the frozen inputs the CLI reads (never the dataset: .dockerignore)
COPY src ./src
COPY configs ./configs
COPY split.json ./
RUN uv sync --locked --no-dev

RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

CMD ["p1", "--help"]
