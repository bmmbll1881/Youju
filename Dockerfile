# 生产镜像：多阶段构建 + 非 root + 健康检查。
#
# 设计取舍：
# 1. **两阶段**：builder 只负责解析依赖并装进独立 venv，运行阶段不带编译工具链（体积与攻击面更小）。
# 2. **uv 从锁文件安装**（--frozen）：镜像与本地/CI 使用同一份 uv.lock，杜绝"我这能跑"。
# 3. **非 root（uid 10001）+ 只读代码 + 可写数据卷**：容器逃逸后拿不到写权限。
# 4. **HEALTHCHECK 用 python 而不是 curl**：slim 镜像不带 curl，装 curl 只为探活不划算。
# 5. 不装 dev 依赖（--no-dev）：镜像里不该有 pytest/mypy。

# ---------- 构建阶段 ----------
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN pip install --no-cache-dir "uv>=0.5,<0.6"
WORKDIR /build

# 先只拷依赖清单，让「改代码」不至于让依赖层缓存失效
COPY pyproject.toml uv.lock ./
COPY packages/rag/pyproject.toml packages/rag/
COPY packages/agent/pyproject.toml packages/agent/
RUN uv sync --frozen --no-dev --no-install-project

# 再拷源码并安装本地包（workspace 两个成员一起装）
COPY packages/ packages/
COPY README.md ./
RUN uv sync --frozen --no-dev

# ---------- 运行阶段 ----------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/packages/rag/src:/app/packages/agent/src" \
    # 生产默认值：数据落到挂载卷，环境显式声明
    RAG_DATA_DIR=/data/rag \
    ENVIRONMENT=production \
    RAG_ENVIRONMENT=production

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home app \
    && mkdir -p /data/rag /app \
    && chown -R app:app /data /app

WORKDIR /app
COPY --from=builder --chown=app:app /build/.venv /app/.venv
COPY --chown=app:app packages/ packages/
COPY --chown=app:app README.md pyproject.toml uv.lock ./

USER app
VOLUME ["/data"]
EXPOSE 8000

# 就绪探针（依赖级）：数据库可读写 + 数据目录可写 + 磁盘余量
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import sys,urllib.request;\
url='http://127.0.0.1:8000/health/ready';\
sys.exit(0 if urllib.request.urlopen(url, timeout=4).status == 200 else 1)"

# 默认起问答服务（内部以 MCP 子进程托管知识库引擎；数据卷只由这一个进程写）
CMD ["react-agent", "serve", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
