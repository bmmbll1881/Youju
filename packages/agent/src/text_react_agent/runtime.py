"""生产运行支撑：环境校验、依赖级就绪探针与 Prometheus 指标渲染。

为什么不能只有 ``/health``
--------------------------
改造前只有一个 ``{"status": "ok", "mcp": ...}`` 的端点：它既当存活探针又当依赖状态，
接进 k8s 后会出现两类典型事故：

* **liveness 查依赖** → 知识库子进程抖动一次，整个 Pod 被反复重启（自愈变成自伤）；
* **readiness 不查依赖** → 上游还没就绪就放流量进来，用户直接看到 5xx。

本模块把两者分开，并把「配置不合格」挡在启动路径上。

知识点
------
* **liveness ≠ readiness**：前者失败才该重启，后者失败只该摘流量。
* **生产配置 fail-fast**：鉴权为空、CORS 通配、多 worker 配内存后端，都是"上线后才发现"的事故；
  在启动路径一次性校验，部署失败比线上出事便宜得多。
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from text_react_agent import config as config_module
from text_react_agent.errors import ConfigurationError

#: 进程启动时刻（用于 ``react_agent_uptime_seconds``）
STARTED_AT = time.time()


# ---------------------------------------------------------------- 生产配置校验


def production_problems(cfg: Any, *, environ: Mapping[str, str] | None = None) -> list[str]:
    """列出生产环境下不安全的配置项（纯函数，便于单测与 doctor 复用）。"""
    env = os.environ if environ is None else environ
    problems: list[str] = []

    if not (cfg.auth_api_key or "").strip():
        problems.append(
            "AUTH_API_KEY 未配置：生产环境必须开启鉴权（否则任何人都能消耗你的 LLM 额度）"
        )
    if "*" in tuple(cfg.cors_allow_origins or ()):
        problems.append("CORS_ALLOW_ORIGINS 不允许包含 '*'：请显式列出来源")
    if not str(cfg.chat_url or "").strip():
        problems.append("CHAT_URL 未配置：生产必须指向可用的 LLM 端点")
    if str(cfg.session_backend) == "memory" and int(env.get("WEB_CONCURRENCY", "1")) > 1:
        problems.append(
            "SESSION_BACKEND=memory 且多 worker：会话与预算不共享，请改用 redis 或 sqlite"
        )
    if cfg.rag_mcp_enabled and str(env.get("RAG_MCP_AUTO_SEED", "")).strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        problems.append(
            "生产环境不应自动灌入演示知识库（RAG_MCP_AUTO_SEED 必须关闭），否则演示数据会混进业务库"
        )
    workspace = Path(cfg.workspace)
    if not workspace.is_absolute():
        problems.append("WORKSPACE 必须是绝对路径：相对路径会随服务启动目录漂移")
    return problems


def validate_runtime(cfg: Any, *, environ: Mapping[str, str] | None = None) -> None:
    """生产环境启动前校验；非生产环境直接放行（本地零配置仍可跑）。

    Raises:
        ConfigurationError: 生产环境且存在问题；异常消息一次性列出全部问题。
    """
    if str(getattr(cfg, "environment", "dev")) != "production":
        return
    problems = production_problems(cfg, environ=environ)
    if problems:
        raise ConfigurationError(
            f"生产配置校验失败（共 {len(problems)} 项）：\n- " + "\n- ".join(problems),
            public_message="服务配置不完整，请联系管理员",
        )


def auto_seed_enabled(cfg: Any, *, environ: Mapping[str, str] | None = None) -> bool:
    """是否允许启动时自动灌入演示知识库。

    规则（默认最保守）：非生产环境默认开；生产环境默认关，除非显式 ``RAG_MCP_AUTO_SEED=true``
    且环境不是 production（生产即使用户写 true 也让 ``validate_runtime`` 报错）。
    """
    env = os.environ if environ is None else environ
    raw = env.get("RAG_MCP_AUTO_SEED")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes"}
    return str(getattr(cfg, "environment", "dev")) != "production"


# ---------------------------------------------------------------- 就绪探针


def readiness(app_state: Any, cfg: Any) -> tuple[bool, dict[str, Any]]:
    """依赖级就绪判断：工作区可写、会话后端可用、知识库后端可用。

    刻意不把「LLM 端点可达」算作就绪：它会引入 1 次外部 RTT，且 LLM 抖动应表现为
    "请求变慢/报错"，而不是"整批摘流量"。
    """
    detail: dict[str, Any] = {"environment": str(getattr(cfg, "environment", "dev"))}
    ok = True

    workspace = Path(cfg.workspace)
    try:
        workspace.mkdir(parents=True, exist_ok=True)
        probe = workspace / ".readiness_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        detail["workspace"] = "ok"
    except OSError as error:
        detail["workspace"] = f"error: {type(error).__name__}"
        ok = False

    backend = str(getattr(cfg, "session_backend", "memory"))
    if backend == "redis":
        try:
            from text_react_agent.budget import _redis_client  # 复用的连接池

            _redis_client(config_module.runtime_env("REDIS_URL", cfg.redis_url)).ping()
            detail["session_backend"] = "ok"
        except Exception as error:
            detail["session_backend"] = f"error: {type(error).__name__}"
            ok = False
    else:
        # memory / sqlite 都是进程内资源，能走到这里即视为可用
        detail["session_backend"] = f"ok ({backend})"

    mcp_status = str(getattr(app_state, "mcp_status", "disabled"))
    detail["knowledge_backend"] = mcp_status
    if mcp_status.startswith("error"):
        ok = False

    return ok, detail
