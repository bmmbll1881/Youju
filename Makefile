# 开发与交付入口：所有常用动作一条命令，避免"每人一套手敲命令"。
# 依赖：uv（https://docs.astral.sh/uv/）。Windows 请在 Git Bash 下执行。

SHELL := /bin/bash
.DEFAULT_GOAL := help

PY := uv run
RAG_TESTS := packages/rag/tests
AGENT_DIR := packages/agent

.PHONY: help install lint format type test test-rag test-agent cov eval audit bench check-config preflight security up down logs ps seed clean

help: ## 列出所有可用目标
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## 安装全部依赖（含 dev）
	uv sync

lint: ## 静态检查
	$(PY) ruff check .
	$(PY) ruff format --check .

format: ## 自动格式化
	$(PY) ruff format .
	$(PY) ruff check . --fix

type: ## 类型检查（两个包）
	$(PY) mypy packages/rag/src/evidence_reflective_rag packages/agent/src/text_react_agent

test: ## 跑全部测试（跨平台入口，等价 make test-rag + test-agent）
	$(PY) python scripts/ops.py test

test-rag: ## 知识库引擎测试
	$(PY) pytest $(RAG_TESTS) -q

test-agent: ## 问答服务测试
	cd $(AGENT_DIR) && uv run pytest -q

cov: ## 覆盖率（本地门槛与 CI 一致：RAG 82% / Agent 68%）
	$(PY) python scripts/ops.py cov

eval: ## 端到端评测（确定性嵌入，离线可跑）
	$(PY) python scripts/ops.py eval

audit: ## 代码减负体检：死代码 / 重复 / 复杂度 / 依赖 / 分层
	$(PY) python scripts/ops.py audit

bench: ## 向量存储形态基准（决定要不要上 ANN 的依据）
	$(PY) python scripts/ops.py bench

check-config: ## 按生产标准校验当前配置（不启动服务）
	$(PY) python scripts/ops.py check-config

preflight: ## 提交前门禁：配置 + 静态 + 类型
	$(PY) python scripts/ops.py preflight

security: ## 依赖漏洞扫描（需要网络）
	$(PY) --with pip-audit pip-audit --skip-editable

up: ## 构建并启动容器（生产拓扑）
	docker compose up -d --build

down: ## 停止容器（保留数据卷）
	docker compose down

logs: ## 跟踪应用日志
	docker compose logs -f app

ps: ## 查看容器状态与健康检查
	docker compose ps

seed: ## 初始化演示知识库（仅开发环境）
	$(PY) python packages/rag/demo/seed_demo.py --data-dir data/rag

clean: ## 清理本地缓存（不动 data/ 与 workspace/）
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
