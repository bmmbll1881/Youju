# 多阶段构建：锁文件安装、非 root、只读代码、可写数据只在外部服务里。
FROM python:3.12-slim AS builder

# 网络受限环境可在构建时覆盖：
#   --build-arg PIP_INDEX_URL=... --build-arg UV_DEFAULT_INDEX=...
#   --build-arg PYPI_PACKAGES_MIRROR=https://mirrors.aliyun.com/pypi/packages
# uv.lock 内 wheel URL 指向 files.pythonhosted.org，--frozen 直接按 URL 下载、不走 index；
# 需要镜像源时用 PYPI_PACKAGES_MIRROR 重写（仅改镜像内的锁文件副本，不动仓库源文件）。
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG UV_DEFAULT_INDEX=https://pypi.org/simple
ARG PYPI_PACKAGES_MIRROR=

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX}

RUN pip install --no-cache-dir "uv>=0.5,<1" && mkdir -p /app
WORKDIR /build

COPY pyproject.toml uv.lock README.md ./
RUN if [ -n "${PYPI_PACKAGES_MIRROR}" ]; then \
        sed -i "s|https://files.pythonhosted.org/packages/|${PYPI_PACKAGES_MIRROR}/|g" uv.lock; \
    fi
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ src/
COPY alembic/ alembic/
COPY alembic.ini ./
RUN uv sync --frozen --no-dev

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src"

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home app \
    && mkdir -p /app && chown -R app:app /app

WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app src/ /app/src/
COPY --chown=app:app alembic/ /app/alembic/
COPY --chown=app:app alembic.ini pyproject.toml README.md ./

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4)"

CMD ["uvicorn", "youju.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
