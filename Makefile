SHELL := /bin/bash
.DEFAULT_GOAL := help
PY := uv run

.PHONY: help install lint format type check test eval eval-update eval-rewrite eval-ragas eval-report perf migrate final-verify container-verify up down logs ps shell

help: ## 列出可用目标
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install: ## 安装依赖（含 dev 工具与 test extra；评测框架另见 eval-ragas）
	uv sync --extra test

lint: ## 静态检查
	$(PY) ruff check .

format: ## 自动格式化
	$(PY) ruff format . && $(PY) ruff check --fix .

type: ## 类型检查
	$(PY) mypy src/youju

check: ## 静态门禁：语法编译 + lint + 类型（测试请用 make test）
	$(PY) python -m compileall -q src alembic
	$(PY) ruff check .
	$(PY) ruff format --check .
	$(PY) mypy src/youju

migrate: ## 执行数据库迁移
	$(PY) alembic upgrade head

test: ## 全量测试 + 覆盖率门禁（85%，与 CI 一致）
	$(PY) pytest tests -q --cov=youju --cov-report=term --cov-fail-under=85

eval: ## 检索/答案质量回归门禁（84 题 / 4 库）
	$(PY) python -m tests.eval.gate --enforce

eval-drift: ## 5 类真实迁移漂移 Mutation 回归门禁（无需外部依赖）
	$(PY) python -m tests.eval.drift_mutations --enforce

eval-update: ## 重新生成评测基线（改动后必须人工 review 再入库）
	$(PY) python -m tests.eval.gate --update-baseline

eval-rewrite: ## 量化 query rewrite 的收益（与 make eval 的结果对比）
	$(PY) python -m tests.eval.gate --rewrite --json-out /tmp/eval-rewrite.json

eval-ragas: ## [可选] Ragas 交叉验证忠诚度（需裁判模型；先 uv sync --extra eval）
	$(PY) --extra eval python -m tests.eval.ragas_suite --limit 5

eval-report: ## [可选] 真实模型评测报告（需 PG/Redis 与模型后端，20 题业务文档，产 reports/*.md）
	$(PY) python -m tests.eval.report

perf: ## [可选] 真实 HTTP 负载验收（须配置 YOUJU_LOAD_BASE_URL/API_KEY/DEPLOYMENT/MODEL/HARDWARE）
	$(PY) pytest tests/performance -v -m performance

container-verify: ## 独立 CI 拓扑：依赖→迁移→production 应用→HTTP 链路；不加载真实模型
	YOUJU_ENV_FILE=.env.example docker compose -p youju-ci-local -f docker-compose.yml -f docker-compose.ci.yml up -d --no-build --wait postgres redis contract-model
	YOUJU_ENV_FILE=.env.example docker compose -p youju-ci-local -f docker-compose.yml -f docker-compose.ci.yml --profile tools run --rm --no-deps migrate
	YOUJU_ENV_FILE=.env.example docker compose -p youju-ci-local -f docker-compose.yml -f docker-compose.ci.yml up -d --no-build --wait app
	docker compose -p youju-ci-local -f docker-compose.yml -f docker-compose.ci.yml cp scripts/container_smoke.py app:/tmp/container_smoke.py
	docker compose -p youju-ci-local -f docker-compose.yml -f docker-compose.ci.yml exec -T app python /tmp/container_smoke.py --models

final-verify: check ## [最后一步] 容器化最终验证：拓扑校验 + 镜像构建（本机无 Docker 时留待远端 CI）
	docker compose config -q
	docker build -t youju:ci .

up: ## [阶段 6] 启动完整容器拓扑（前置：make check + 阶段 0-5 gate 全绿）
	docker compose config -q
	docker compose up -d --build

down: ## 停止（保留数据卷）
	docker compose down

logs: ## 跟踪应用日志
	docker compose logs -f app

ps: ## 查看容器状态
	docker compose ps

shell: ## 进入应用容器
	docker compose exec app /bin/bash
