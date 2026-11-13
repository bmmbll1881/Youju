"""命令行：知识库管理（list/info/delete）与嵌入配置解析。

CLI 是运维入口，出错代价高：删除前必须预览、别名解析要能兜住错误输入、
表格对齐按显示宽度（CJK 占两列）。
"""

import argparse
import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container

from text_react_agent import config as config_module
from text_react_agent import react_agent_cli


@pytest.fixture
def rag_home(tmp_path, monkeypatch):
    """准备一个带两个知识库的临时数据目录，并让 CLI 指向它。"""
    data_dir = tmp_path / "rag"
    settings = Settings(
        data_dir=data_dir,
        embedding_provider="deterministic",
        embedding_dimensions=384,
        llm_api_key=None,
        enable_reflection=False,
    )
    container = Container(settings)
    container.initialize()

    for name, filename, body in [
        ("财务报告", "report.md", "# 财务\n\n2025年第三季度营业收入为100万元。\n"),
        ("合同条款", "contract.md", "# 合同\n\n合同有效期自2025年1月1日起。\n"),
    ]:
        knowledge_base = container.repository.create_knowledge_base(name)
        container.ingestion.accept_upload(knowledge_base.id, filename, body.encode("utf-8"))
        asyncio.run(container.ingestion.build_index(knowledge_base.id, activate=True))

    manifest = {
        "data_dir": str(data_dir),
        "knowledge_bases": {
            "financial_report": {"name": "财务报告", "knowledge_base_id": "kb_1"},
            "contract": {"name": "合同条款", "knowledge_base_id": "kb_2"},
        },
    }
    (data_dir / "runtime_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    monkeypatch.setattr(react_agent_cli, "_bootstrap_env", lambda: None)
    monkeypatch.setattr(
        config_module,
        "config",
        SimpleNamespace(rag_mcp_data_dir=data_dir, rag_mcp_project=tmp_path),
    )
    return data_dir


def run_cli(func, **kwargs) -> int:
    return func(argparse.Namespace(**kwargs))


def test_kb_list_shows_name_alias_and_vector_space(rag_home, capsys):
    exit_code = run_cli(react_agent_cli._cmd_kb_list)

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "财务报告" in out and "financial_report" in out
    assert "合同条款" in out
    assert "deterministic" in out, "向量空间要能一眼看出用的是哪种嵌入"


def test_kb_list_handles_empty_data_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(react_agent_cli, "_bootstrap_env", lambda: None)
    monkeypatch.setattr(
        config_module,
        "config",
        SimpleNamespace(rag_mcp_data_dir=tmp_path / "empty", rag_mcp_project=tmp_path),
    )
    exit_code = run_cli(react_agent_cli._cmd_kb_list)

    assert exit_code == 0
    assert "还没有知识库" in capsys.readouterr().out


def test_kb_info_prints_documents_and_versions(rag_home, capsys):
    exit_code = run_cli(react_agent_cli._cmd_kb_info, name="财务报告")

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "report.md" in out
    assert "活跃片段" in out
    assert "*" in out, "活跃索引要有标记"


def test_kb_info_reports_unknown_name(rag_home, capsys):
    exit_code = run_cli(react_agent_cli._cmd_kb_info, name="不存在的库")

    out = capsys.readouterr().out
    assert exit_code == 2
    assert "未找到知识库" in out
    assert "财务报告" in out, "应提示可用的库名"


def test_kb_delete_without_yes_only_previews(rag_home, capsys):
    exit_code = run_cli(react_agent_cli._cmd_kb_delete, name="合同条款", yes=False)

    out = capsys.readouterr().out
    assert exit_code == 1
    assert "不可逆" in out and "--yes" in out
    # 数据必须还在
    container = Container(Settings(data_dir=rag_home, embedding_provider="deterministic"))
    assert container.repository.find_knowledge_base_by_name("合同条款") is not None


def test_kb_delete_removes_data_objects_and_manifest_entry(rag_home, capsys):
    container = Container(Settings(data_dir=rag_home, embedding_provider="deterministic"))
    target = container.repository.find_knowledge_base_by_name("合同条款")
    assert target is not None
    object_files_before = [p for p in (rag_home / "objects").rglob("*") if p.is_file()]

    exit_code = run_cli(react_agent_cli._cmd_kb_delete, name="合同条款", yes=True)

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "已删除" in out
    assert container.repository.get_knowledge_base(target.id) is None
    assert container.repository.list_documents(target.id) == []
    assert container.repository.list_index_versions(target.id) == []
    object_files_after = [p for p in (rag_home / "objects").rglob("*") if p.is_file()]
    assert len(object_files_after) < len(object_files_before)

    manifest = json.loads((rag_home / "runtime_manifest.json").read_text(encoding="utf-8"))
    assert "contract" not in manifest["knowledge_bases"]
    assert "financial_report" in manifest["knowledge_bases"]


def test_kb_delete_keeps_object_shared_with_other_knowledge_base(tmp_path, monkeypatch, capsys):
    """两个库导入同一份内容时共用对象文件，删其中一个不能把文件删掉。"""
    data_dir = tmp_path / "rag"
    settings = Settings(data_dir=data_dir, embedding_provider="deterministic", llm_api_key=None)
    container = Container(settings)
    container.initialize()
    shared = b"# shared\n\nsame content\n"
    first = container.repository.create_knowledge_base("库一")
    second = container.repository.create_knowledge_base("库二")
    for knowledge_base in (first, second):
        container.ingestion.accept_upload(knowledge_base.id, "same.md", shared)
        asyncio.run(container.ingestion.build_index(knowledge_base.id, activate=True))

    monkeypatch.setattr(react_agent_cli, "_bootstrap_env", lambda: None)
    monkeypatch.setattr(
        config_module,
        "config",
        SimpleNamespace(rag_mcp_data_dir=data_dir, rag_mcp_project=tmp_path),
    )
    object_files_before = [p for p in (data_dir / "objects").rglob("*") if p.is_file()]

    assert run_cli(react_agent_cli._cmd_kb_delete, name="库一", yes=True) == 0

    object_files_after = [p for p in (data_dir / "objects").rglob("*") if p.is_file()]
    assert object_files_after == object_files_before, "另一个库仍在引用该对象"


def test_kb_delete_reports_unknown_name(rag_home, capsys):
    exit_code = run_cli(react_agent_cli._cmd_kb_delete, name="没有这个库", yes=True)

    assert exit_code == 2
    assert "未找到知识库" in capsys.readouterr().out


def _make_index_db(data_dir, spaces: list[tuple[str, str, int]], statuses: list[str]):
    data_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(data_dir / "evidence_reflective_rag.sqlite3")
    connection.execute("CREATE TABLE index_versions (id TEXT, status TEXT, config_json TEXT)")
    for index, (backend, model, dim) in enumerate(spaces):
        connection.execute(
            "INSERT INTO index_versions VALUES (?, ?, ?)",
            (
                f"idx_{index}",
                statuses[index],
                json.dumps(
                    {
                        "embedding_backend": backend,
                        "embedding_model": model,
                        "embedding_dimensions": dim,
                    }
                ),
            ),
        )
    connection.commit()
    connection.close()


def _collect(capsys):
    return capsys.readouterr().out


def test_active_index_embedding_reads_only_active_versions(tmp_path):
    _make_index_db(
        tmp_path,
        [("deterministic", "x", 384), ("ollama", "qwen3-embedding:0.6b", 1024)],
        ["inactive", "active"],
    )
    spaces = react_agent_cli._active_index_embedding(tmp_path)
    assert spaces == [("ollama", "qwen3-embedding:0.6b", 1024)]


def test_active_index_embedding_returns_empty_without_database(tmp_path):
    assert react_agent_cli._active_index_embedding(tmp_path / "missing") == []
    assert react_agent_cli._active_index_embedding(None) == []


def test_embedding_section_reports_offline_backend_and_mistmatch(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSIONS", "384")

    _make_index_db(tmp_path, [("ollama", "qwen3-embedding:0.6b", 1024)], ["active"])

    statuses: list[bool] = []

    def line(status: bool, label: str, detail: str = "") -> None:
        statuses.append(status)

    react_agent_cli._embedding_section(line, tmp_path)

    output = _collect(capsys)
    assert "deterministic" in output
    assert "[WARN]" in output
    assert "react-agent reindex" in output
    assert all(statuses), "配置本身没问题，不应有 FAIL"


def test_embedding_section_reports_consistent_index(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSIONS", "384")

    _make_index_db(tmp_path, [("deterministic", "text-embedding-3-small", 384)], ["active"])

    react_agent_cli._embedding_section(lambda *args, **kwargs: None, tmp_path)

    output = _collect(capsys)
    assert "与配置一致" in output
    assert "[WARN]" not in output


def test_embedding_section_without_index_says_not_built(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "deterministic")

    react_agent_cli._embedding_section(lambda *args, **kwargs: None, tmp_path / "empty")

    output = _collect(capsys)
    assert "尚未建立" in output


def test_env_template_matches_code_defaults():
    """模板与代码默认值必须一致：四个演示库别名 + 文件工具后缀，避免两端各写一份后漂移。"""
    from pathlib import Path

    from text_react_agent.defaults import (
        DEFAULT_ALLOWED_SUFFIXES,
        DEFAULT_KB,
        DEFAULT_KB_ALIASES,
    )

    template = Path(__file__).resolve().parents[3] / ".env.example"
    values = {}
    for line in template.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()

    assert values["RAG_MCP_KB_ALIASES"] == DEFAULT_KB_ALIASES
    assert values["RAG_MCP_DEFAULT_KB"] == DEFAULT_KB
    assert values["ALLOWED_SUFFIXES"] == DEFAULT_ALLOWED_SUFFIXES
    assert len(DEFAULT_KB_ALIASES.split(",")) == 4


def test_kb_aliases_work_without_env(monkeypatch):
    """不配 .env、也不经 CLI bootstrap 时，四个演示库在 config 与 CLI 里都可见。"""
    monkeypatch.delenv("RAG_MCP_KB_ALIASES", raising=False)
    monkeypatch.delenv("RAG_MCP_DEFAULT_KB", raising=False)
    monkeypatch.setenv("CHAT_URL", "https://example.test/chat")

    cfg = config_module.Config.from_env()
    assert cfg.rag_mcp_default_kb == "financial_report"
    assert "quarterly=季度经营数据" in cfg.rag_mcp_kb_aliases
    assert react_agent_cli._resolve_kb_name("quarterly") == "季度经营数据"
    assert react_agent_cli._resolve_kb_name("products") == "产品线数据"
