"""依赖边界：评测框架可以引入，但不许长进运行时。

Ragas 是引入评测能力的正确选择，但它会拖进 langchain / langgraph / datasets 这一整套。
本项目与 LocalLife 的边界是「不做多 Agent 编排」，如果哪天有人在 ``src/`` 里
``import ragas``，架构就会悄悄滑坡。这条测试把话讲明白，并让 CI 挡住。
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = {"ragas", "langchain", "langchain_core", "langgraph", "datasets", "pandas"}


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_runtime_dependencies_stay_lean():
    project = _pyproject()["project"]
    names = {
        requirement.split(">")[0].split("<")[0].split("=")[0].split("[")[0].strip().lower()
        for requirement in project["dependencies"]
    }
    assert not (names & FORBIDDEN), f"运行时依赖里混进了评测框架：{sorted(names & FORBIDDEN)}"
    # 向量只做「写库 / 传参」，排序与距离计算在 PG 侧完成；不引入数值栈。
    assert not (names & {"numpy", "pandas", "scipy"}), "运行时依赖里混进了数值计算栈"


def test_eval_extra_carries_the_framework():
    extras = _pyproject()["project"]["optional-dependencies"]
    assert "eval" in extras, "Ragas 应作为可选 extra 安装，而不是运行时依赖"
    assert any(item.startswith("ragas") for item in extras["eval"])


def test_src_never_imports_eval_frameworks():
    offenders: list[str] = []
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                root = module.split(".")[0]
                if root in FORBIDDEN:
                    offenders.append(f"{path.relative_to(ROOT)}: import {module}")
    assert not offenders, "运行时不得依赖评测框架：" + "；".join(offenders)


def test_src_has_no_multi_agent_orchestration_imports():
    """与 LocalLife 的边界：本项目只做「单次问答 + 校验」，不做编排和会话状态。"""
    banned = {"langgraph", "arq", "celery", "rq", "aioredis"}
    offenders: list[str] = []
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            module = ""
            if isinstance(node, ast.Import):
                module = " ".join(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
            root = module.split(".")[0].split(" ")[0]
            if root in banned:
                offenders.append(f"{path.relative_to(ROOT)}: import {module}")
    assert not offenders, "越界依赖：" + "；".join(offenders)
