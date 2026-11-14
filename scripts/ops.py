"""跨平台交付入口：`make` 的等价实现（Windows / CI / 容器里都能跑）。

为什么还要一个 Python 脚本
--------------------------
``Makefile`` 在 Linux/macOS 与 CI 里很好用，但 Windows 开发机上通常没有 ``make``
（本仓库就踩过：文档写着「一条命令」，实际得手敲 ``uv run ...``）。把**判定逻辑**
放进 Python 脚本、``Makefile`` 只做转发，可以保证：

* 同一套门禁在开发者机器、CI、容器里**行为一致**（不会出现"make 里有、本地没有"）；
* 门禁逻辑可单测、可被其它脚本复用（例如 pre-commit 钩子）。

用法::

    uv run python scripts/ops.py check-config   # 按生产标准校验当前配置
    uv run python scripts/ops.py preflight      # check-config + ruff + mypy
    uv run python scripts/ops.py test           # 两套测试
    uv run python scripts/ops.py cov            # 覆盖率门槛（与 CI 一致）
    uv run python scripts/ops.py eval           # 48 条端到端评测（确定性嵌入）
    uv run python scripts/ops.py bench          # 向量存储形态基准
    uv run python scripts/ops.py audit          # 代码减负体检（死代码/重复/复杂度/依赖/分层）
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _run(command: list[str], *, env: dict[str, str] | None = None) -> int:
    """执行子命令并原样透传输出（CI 日志里要看得见真实报错）。"""
    merged = {**os.environ, **(env or {})}
    print(f"$ {' '.join(command)}", flush=True)
    return subprocess.call(command, cwd=str(ROOT), env=merged)


def check_config() -> int:
    """按生产标准校验两个包的配置；返回 0 通过 / 1 不通过。

    刻意用 ``production`` 口径校验当前配置：这样开发机也能提前发现
    「上线才炸」的项（鉴权为空、相对路径、确定性嵌入）。
    """
    os.environ.setdefault("ENVIRONMENT", "production")
    os.environ.setdefault("RAG_ENVIRONMENT", "production")
    os.environ.setdefault("RAG_DATA_DIR", str(ROOT / "data" / "rag"))
    os.environ.setdefault("WORKSPACE", str(ROOT / "workspace"))
    sys.path[:0] = [
        str(ROOT / "packages" / "rag" / "src"),
        str(ROOT / "packages" / "agent" / "src"),
    ]

    from evidence_reflective_rag.config import Settings
    from evidence_reflective_rag.runtime import production_problems
    from text_react_agent import runtime as agent_runtime
    from text_react_agent.config import Config

    problems = [
        *production_problems(Settings()),
        *agent_runtime.production_problems(Config.from_env(require_chat_url=False)),
    ]
    if problems:
        print("配置校验未通过（生产标准）：")
        for index, item in enumerate(problems, start=1):
            print(f"  {index}. {item}")
        print(
            "\n提示：这些项在 dev 下允许，但上线前必须修掉（见 docs/operations/production-checklist.md）。"
        )
        return 1
    print("配置校验通过（生产标准）")
    return 0


def preflight() -> int:
    """提交/发布前门禁：配置 + 静态 + 类型。"""
    steps = [
        check_config(),
        _run([PY, "-m", "ruff", "check", "."]),
        _run([PY, "-m", "ruff", "format", "--check", "."]),
        _run(
            [
                PY,
                "-m",
                "mypy",
                "packages/rag/src/evidence_reflective_rag",
                "packages/agent/src/text_react_agent",
            ]
        ),
    ]
    failed = [index for index, code in enumerate(steps) if code != 0]
    print("preflight OK" if not failed else f"preflight 失败（第 {failed} 步）")
    return 0 if not failed else 1


def test() -> int:
    return _run([PY, "-m", "pytest", "packages/rag/tests", "-q"]) or _run(
        [PY, "-m", "pytest", "-q"], env={"PYTHONPATH": str(ROOT / "packages" / "agent" / "src")}
    )


def cov() -> int:
    """覆盖率门槛与 CI 保持一致（RAG 82% / Agent 68%）。"""
    rag = _run(
        [
            PY,
            "-m",
            "pytest",
            "packages/rag/tests",
            "-q",
            "--cov=packages/rag/src/evidence_reflective_rag",
            "--cov-fail-under=82",
        ]
    )
    agent = _run(
        [
            PY,
            "-m",
            "pytest",
            "-q",
            "--cov=text_react_agent",
            "--cov-fail-under=68",
            "--rootdir",
            str(ROOT / "packages" / "agent"),
        ],
        env={"PYTHONPATH": str(ROOT / "packages" / "agent" / "src")},
    )
    return rag or agent


def evaluate() -> int:
    return _run(
        [PY, "-m", "text_react_agent.react_agent_cli", "eval"],
        env={
            "RAG_EMBEDDING_PROVIDER": "deterministic",
            "RAG_EMBEDDING_DIMENSIONS": "384",
            "PYTHONPATH": os.pathsep.join(
                [
                    str(ROOT / "packages" / "rag" / "src"),
                    str(ROOT / "packages" / "agent" / "src"),
                    str(ROOT / "packages" / "agent"),
                ]
            ),
        },
    )


def bench() -> int:
    return _run(
        [
            PY,
            "packages/rag/demo/bench_vector_storage.py",
            "--sizes",
            "10000",
            "50000",
        ]
    )


def audit() -> int:
    """代码减负体检：五个工具各答一个问题，全部只报告、不自动改。

    设计原则：**先 reporting，看误报，调阈值，再把稳定的提升为阻断**。
    这里把「净度」类检查（死代码、重复、依赖、分层）当门禁，
    把「复杂度」当趋势指标——复杂度没有绝对好坏，阈值一刀切会逼出无意义的拆分。
    """
    blocking = [
        ("死代码（vulture，置信度≥80）", [PY, "-m", "vulture"]),
        (
            "重复代码（pylint duplicate-code，≥8 行）",
            [
                PY,
                "-m",
                "pylint",
                "packages/rag/src",
                "packages/agent/src",
                "--score=n",
            ],
        ),
        ("依赖声明与使用一致（deptry）", [PY, "-m", "deptry", "."]),
        (
            "分层依赖契约（import-linter）",
            [
                PY,
                "-c",
                "from importlinter.cli import lint_imports_command; raise SystemExit(lint_imports_command())",
            ],
        ),
    ]
    results = {label: _run(cmd) for label, cmd in blocking}

    # 复杂度只报告：E 级（31-40）以上值得看一眼，但不阻断合并。
    print("\n$ radon cc -n E（复杂度 ≥31，仅提示）", flush=True)
    subprocess.call(
        [PY, "-m", "radon", "cc", "packages/rag/src", "packages/agent/src", "-s", "-n", "E"],
        cwd=str(ROOT),
    )

    failed = [label for label, code in results.items() if code != 0]
    if failed:
        print("\naudit 未通过：")
        for label in failed:
            print(f"  - {label}")
        return 1
    print("\naudit OK：无死代码、无 8 行以上重复、依赖一致、分层契约成立")
    return 0


COMMANDS = {
    "check-config": check_config,
    "preflight": preflight,
    "test": test,
    "cov": cov,
    "eval": evaluate,
    "bench": bench,
    "audit": audit,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="跨平台交付入口")
    parser.add_argument("command", choices=sorted(COMMANDS))
    return COMMANDS[parser.parse_args().command]()


if __name__ == "__main__":
    raise SystemExit(main())
