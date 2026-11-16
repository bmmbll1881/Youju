# 当前提交的独立容器协议验收

Source: `fb94e124603524db18327b1b6f43b5ec1e557412`。production + contract-model；不是模型效果或负载测试。项目 `youju-demo-20261116`，独立新卷，端口 18086。

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml config -q

```text

exit_code=0
```

## docker build --label org.opencontainers.image.revision=fb94e124603524db18327b1b6f43b5ec1e557412 -t youju:2.0 -t youju:demo-2026-11-16 .

```text
#0 building with "desktop-linux" instance using docker driver

#1 [internal] load build definition from Dockerfile
#1 transferring dockerfile: 2.16kB 0.0s done
#1 DONE 0.0s

#2 [internal] load metadata for docker.io/library/python:3.12-slim
#2 DONE 0.0s

#3 [internal] load .dockerignore
#3 transferring context: 386B done
#3 DONE 0.0s

#4 [builder  1/10] FROM docker.io/library/python:3.12-slim
#4 DONE 0.0s

#5 [internal] load build context
#5 transferring context: 148.89kB 0.0s done
#5 DONE 0.0s

#6 [builder  2/10] RUN pip install --no-cache-dir "uv>=0.5,<1" && mkdir -p /app
#6 CACHED

#7 [builder  3/10] WORKDIR /build
#7 CACHED

#8 [builder  4/10] COPY pyproject.toml uv.lock README.md ./
#8 DONE 0.1s

#9 [builder  5/10] RUN if [ -n "" ]; then         sed -i "s|https://files.pythonhosted.org/packages/|/|g" uv.lock;     fi
#9 DONE 0.9s

#10 [builder  6/10] RUN uv sync --frozen --no-dev --no-install-project
#10 0.742 Using CPython 3.12.16 interpreter at: /usr/local/bin/python3
#10 0.745 Creating virtual environment at: /app/.venv
#10 1.918 Downloading lxml (5.0MiB)
#10 1.989 Downloading pydantic-core (2.2MiB)
#10 2.103 Downloading sqlalchemy (4.5MiB)
#10 2.103 Downloading uvloop (4.3MiB)
#10 2.159 Downloading asyncpg (3.6MiB)
#10 2.255 Downloading grpcio (7.0MiB)
#10 4.286  Downloaded pydantic-core
#10 5.071  Downloaded asyncpg
#10 5.327  Downloaded uvloop
#10 5.343  Downloaded sqlalchemy
#10 5.534  Downloaded lxml
#10 5.660  Downloaded grpcio
#10 5.663 Prepared 61 packages in 4.87s
#10 6.253 Installed 61 packages in 587ms
#10 7.532 Bytecode compiled 1874 files in 1.27s
#10 7.533  + alembic==1.20.1
#10 7.533  + annotated-doc==0.0.6
#10 7.533  + annotated-types==0.8.0
#10 7.533  + anyio==4.16.0
#10 7.533  + asgiref==3.13.0
#10 7.533  + asyncpg==0.32.0
#10 7.533  + beautifulsoup4==4.15.0
#10 7.533  + certifi==2026.10.23
#10 7.533  + charset-normalizer==3.5.2
#10 7.533  + click==8.5.1
#10 7.533  + fastapi==0.163.0
#10 7.533  + googleapis-common-protos==1.76.0
#10 7.533  + greenlet==3.5.6
#10 7.533  + grpcio==1.85.1
#10 7.533  + h11==0.16.0
#10 7.533  + httpcore==1.0.9
#10 7.533  + httptools==0.9.0
#10 7.533  + httpx==0.28.1
#10 7.533  + idna==3.20
#10 7.533  + lxml==6.1.3
#10 7.533  + mako==1.4.3
#10 7.533  + markupsafe==3.0.4
#10 7.533  + opentelemetry-api==1.45.2
#10 7.533  + opentelemetry-exporter-http-transport==0.66b2
#10 7.533  + opentelemetry-exporter-otlp==1.45.2
#10 7.533  + opentelemetry-exporter-otlp-common==0.66b2
#10 7.533  + opentelemetry-exporter-otlp-proto-common==1.45.2
#10 7.533  + opentelemetry-exporter-otlp-proto-grpc==1.45.2
#10 7.533  + opentelemetry-exporter-otlp-proto-http==1.45.2
#10 7.533  + opentelemetry-instrumentation==0.66b2
#10 7.533  + opentelemetry-instrumentation-asgi==0.66b2
#10 7.533  + opentelemetry-instrumentation-fastapi==0.66b2
#10 7.533  + opentelemetry-proto==1.45.2
#10 7.533  + opentelemetry-sdk==1.45.2
#10 7.533  + opentelemetry-semantic-conventions==0.66b2
#10 7.533  + opentelemetry-util-http==0.66b2
#10 7.533  + packaging==26.3
#10 7.533  + prometheus-client==0.26.0
#10 7.533  + protobuf==7.36.2
#10 7.533  + pydantic==2.14.3
#10 7.533  + pydantic-core==2.50.4
#10 7.533  + pydantic-settings==2.16.3
#10 7.533  + pypdf==6.21.4
#10 7.533  + python-docx==1.2.0
#10 7.533  + python-dotenv==1.2.4
#10 7.533  + python-multipart==0.0.33
#10 7.533  + pyyaml==6.0.3
#10 7.533  + redis==6.4.0
#10 7.533  + requests==2.34.2
#10 7.533  + soupsieve==4.1.1
#10 7.533  + sqlalchemy==2.1.8
#10 7.533  + starlette==1.10.0
#10 7.534  + structlog==25.5.0
#10 7.534  + typing-extensions==4.16.0
#10 7.534  + typing-inspection==0.4.5
#10 7.534  + urllib3==2.8.0
#10 7.534  + uvicorn==0.54.0
#10 7.534  + uvloop==0.23.0
#10 7.534  + watchfiles==1.3.0
#10 7.534  + websockets==17.4
#10 7.534  + wrapt==2.5.2
#10 DONE 7.7s

#11 [builder  7/10] COPY src/ src/
#11 DONE 0.1s

#12 [builder  8/10] COPY alembic/ alembic/
#12 DONE 0.1s

#13 [builder  9/10] COPY alembic.ini ./
#13 DONE 0.0s

#14 [builder 10/10] RUN uv sync --frozen --no-dev
#14 0.435    Building youju @ file:///build
#14 6.357       Built youju @ file:///build
#14 6.363 Prepared 1 package in 5.93s
#14 6.365 Installed 1 package in 2ms
#14 6.718 Bytecode compiled 1874 files in 352ms
#14 6.718  + youju==2.0.0 (from file:///build)
#14 DONE 6.7s

#15 [runtime 2/7] RUN groupadd --system --gid 10001 app     && useradd --system --uid 10001 --gid app --create-home app     && mkdir -p /app && chown -R app:app /app
#15 CACHED

#16 [runtime 3/7] WORKDIR /app
#16 CACHED

#17 [runtime 4/7] COPY --from=builder --chown=app:app /app/.venv /app/.venv
#17 DONE 0.6s

#18 [runtime 5/7] COPY --chown=app:app src/ /app/src/
#18 DONE 0.0s

#19 [runtime 6/7] COPY --chown=app:app alembic/ /app/alembic/
#19 DONE 0.0s

#20 [runtime 7/7] COPY --chown=app:app alembic.ini pyproject.toml README.md ./
#20 DONE 0.0s

#21 exporting to image
#21 exporting layers
#21 exporting layers 0.6s done
#21 writing image sha256:697e66ac13b2bc79a38eb6b76d8b445ea68fe54239a633052692223e3f84a968 done
#21 naming to docker.io/library/youju:2.0 done
#21 naming to docker.io/library/youju:demo-2026-11-16 done
#21 DONE 0.7s
exit_code=0
```

## docker image inspect youju:demo-2026-11-16 --format {{.Id}}

```text
sha256:697e66ac13b2bc79a38eb6b76d8b445ea68fe54239a633052692223e3f84a968
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml up -d --no-build --wait --wait-timeout 90 postgres redis contract-model

```text
 Volume youju-demo-20261116_pg-data Creating
 Volume youju-demo-20261116_redis-data Creating
 Network youju-demo-20261116_default Creating
 Volume youju-demo-20261116_pg-data Creating
 Volume youju-demo-20261116_redis-data Creating
 Network youju-demo-20261116_default Creating
 Volume youju-demo-20261116_pg-data Created
 Volume youju-demo-20261116_redis-data Created
 Volume youju-demo-20261116_redis-data Created
 Volume youju-demo-20261116_pg-data Created
 Network youju-demo-20261116_default Created
 Network youju-demo-20261116_default Created
 Container youju-demo-20261116-redis-1 Creating
 Container youju-demo-20261116-contract-model-1 Creating
 Container youju-demo-20261116-postgres-1 Creating
 Container youju-demo-20261116-contract-model-1 Created
 Container youju-demo-20261116-postgres-1 Created
 Container youju-demo-20261116-redis-1 Created
 Container youju-demo-20261116-redis-1 Starting
 Container youju-demo-20261116-contract-model-1 Starting
 Container youju-demo-20261116-postgres-1 Starting
 Container youju-demo-20261116-redis-1 Started
 Container youju-demo-20261116-contract-model-1 Started
 Container youju-demo-20261116-postgres-1 Started
 Container youju-demo-20261116-postgres-1 Waiting
 Container youju-demo-20261116-redis-1 Waiting
 Container youju-demo-20261116-contract-model-1 Waiting
 Container youju-demo-20261116-contract-model-1 Healthy
 Container youju-demo-20261116-redis-1 Healthy
 Container youju-demo-20261116-postgres-1 Healthy
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml --profile tools run --rm --no-deps migrate

```text
 Container youju-demo-20261116-migrate-run-0326859c5c18 Creating
 Container youju-demo-20261116-migrate-run-0326859c5c18 Created
INFO  [alembic.runtime.migration] Context impl PostgresqlImpl.
INFO  [alembic.runtime.migration] Will assume transactional DDL.
INFO  [alembic.runtime.migration] Running upgrade  -> 0001, 初始 schema：租户隔离 + 版本化索引 + 按模型分表的 pgvector 混合检索。
INFO  [alembic.runtime.migration] Running upgrade 0001 -> 0002, 检索升级：BM25 倒排表 + 父子块 + 索引统计。
INFO  [alembic.runtime.migration] Running upgrade 0002 -> 0003, 缓存失效依据：``knowledge_bases.content_epoch``。
INFO  [alembic.runtime.migration] Running upgrade 0003 -> 0004, 文档生命周期：``pending`` → ``ready`` → ``superseded`` / ``failed``。
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml up -d --no-build --wait --wait-timeout 90 app

```text
 Container youju-demo-20261116-contract-model-1 Running
 Container youju-demo-20261116-postgres-1 Running
 Container youju-demo-20261116-redis-1 Running
 Container youju-demo-20261116-app-1 Creating
 Container youju-demo-20261116-app-1 Created
 Container youju-demo-20261116-contract-model-1 Waiting
 Container youju-demo-20261116-postgres-1 Waiting
 Container youju-demo-20261116-redis-1 Waiting
 Container youju-demo-20261116-redis-1 Healthy
 Container youju-demo-20261116-contract-model-1 Healthy
 Container youju-demo-20261116-postgres-1 Healthy
 Container youju-demo-20261116-app-1 Starting
 Container youju-demo-20261116-app-1 Started
 Container youju-demo-20261116-redis-1 Waiting
 Container youju-demo-20261116-app-1 Waiting
 Container youju-demo-20261116-contract-model-1 Waiting
 Container youju-demo-20261116-postgres-1 Waiting
 Container youju-demo-20261116-postgres-1 Healthy
 Container youju-demo-20261116-contract-model-1 Healthy
 Container youju-demo-20261116-redis-1 Healthy
 Container youju-demo-20261116-app-1 Healthy
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml exec -T app alembic current

```text
INFO  [alembic.runtime.migration] Context impl PostgresqlImpl.
INFO  [alembic.runtime.migration] Will assume transactional DDL.
0004 (head)
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml cp scripts/container_smoke.py app:/tmp/container_smoke.py

```text
 youju-demo-20261116-app-1 Copying scripts/container_smoke.py to youju-demo-20261116-app-1:/tmp/container_smoke.py
 youju-demo-20261116-app-1 Copied scripts/container_smoke.py to youju-demo-20261116-app-1:/tmp/container_smoke.py
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml exec -T app python /tmp/container_smoke.py --models --state /tmp/smoke-state.json

```text
{"result": "CONTAINER_SMOKE_PASSED", "models": true}
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml restart app

```text
 Container youju-demo-20261116-app-1 Restarting
 Container youju-demo-20261116-app-1 Started
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml up -d --no-build --wait --wait-timeout 90 app

```text
 Container youju-demo-20261116-contract-model-1 Running
 Container youju-demo-20261116-postgres-1 Running
 Container youju-demo-20261116-redis-1 Running
 Container youju-demo-20261116-app-1 Running
 Container youju-demo-20261116-redis-1 Waiting
 Container youju-demo-20261116-postgres-1 Waiting
 Container youju-demo-20261116-contract-model-1 Waiting
 Container youju-demo-20261116-postgres-1 Healthy
 Container youju-demo-20261116-redis-1 Healthy
 Container youju-demo-20261116-contract-model-1 Healthy
 Container youju-demo-20261116-postgres-1 Waiting
 Container youju-demo-20261116-redis-1 Waiting
 Container youju-demo-20261116-app-1 Waiting
 Container youju-demo-20261116-contract-model-1 Waiting
 Container youju-demo-20261116-redis-1 Healthy
 Container youju-demo-20261116-postgres-1 Healthy
 Container youju-demo-20261116-contract-model-1 Healthy
 Container youju-demo-20261116-app-1 Healthy
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml exec -T app python /tmp/container_smoke.py --resume --state /tmp/smoke-state.json

```text
CONTAINER_RESTART_PERSISTENCE_PASSED
exit_code=0
```

## docker compose -p youju-demo-20261116 -f docker-compose.yml -f docker-compose.ci.yml down -v --remove-orphans

```text
 Container youju-demo-20261116-app-1 Stopping
 Container youju-demo-20261116-app-1 Stopped
 Container youju-demo-20261116-app-1 Removing
 Container youju-demo-20261116-app-1 Removed
 Container youju-demo-20261116-postgres-1 Stopping
 Container youju-demo-20261116-contract-model-1 Stopping
 Container youju-demo-20261116-redis-1 Stopping
 Container youju-demo-20261116-postgres-1 Stopped
 Container youju-demo-20261116-postgres-1 Removing
 Container youju-demo-20261116-postgres-1 Removed
 Container youju-demo-20261116-redis-1 Stopped
 Container youju-demo-20261116-redis-1 Removing
 Container youju-demo-20261116-redis-1 Removed
 Container youju-demo-20261116-contract-model-1 Stopped
 Container youju-demo-20261116-contract-model-1 Removing
 Container youju-demo-20261116-contract-model-1 Removed
 Volume youju-demo-20261116_redis-data Removing
 Network youju-demo-20261116_default Removing
 Volume youju-demo-20261116_pg-data Removing
 Volume youju-demo-20261116_pg-data Removed
 Volume youju-demo-20261116_redis-data Removed
 Network youju-demo-20261116_default Removed
exit_code=0
```
