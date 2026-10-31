"""知识库管理命令：list / info / delete。

删除是不可逆操作，命令层面也要守住两件事：不加 `--yes` 不删除、删完要把运行时清单同步掉
（否则 eval 和联调 Demo 还会去找已经不存在的库）。
"""

import argparse
import asyncio
import json
from types import SimpleNamespace

import pytest
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container

import config as config_module
import react_agent_cli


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


def _run(func, **kwargs) -> int:
    return func(argparse.Namespace(**kwargs))


def test_kb_list_shows_name_alias_and_vector_space(rag_home, capsys):
    exit_code = _run(react_agent_cli._cmd_kb_list)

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
    exit_code = _run(react_agent_cli._cmd_kb_list)

    assert exit_code == 0
    assert "还没有知识库" in capsys.readouterr().out


def test_kb_info_prints_documents_and_versions(rag_home, capsys):
    exit_code = _run(react_agent_cli._cmd_kb_info, name="财务报告")

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "report.md" in out
    assert "活跃片段" in out
    assert "*" in out, "活跃索引要有标记"


def test_kb_info_reports_unknown_name(rag_home, capsys):
    exit_code = _run(react_agent_cli._cmd_kb_info, name="不存在的库")

    out = capsys.readouterr().out
    assert exit_code == 2
    assert "未找到知识库" in out
    assert "财务报告" in out, "应提示可用的库名"


def test_kb_delete_without_yes_only_previews(rag_home, capsys):
    exit_code = _run(react_agent_cli._cmd_kb_delete, name="合同条款", yes=False)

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

    exit_code = _run(react_agent_cli._cmd_kb_delete, name="合同条款", yes=True)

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

    assert _run(react_agent_cli._cmd_kb_delete, name="库一", yes=True) == 0

    object_files_after = [p for p in (data_dir / "objects").rglob("*") if p.is_file()]
    assert object_files_after == object_files_before, "另一个库仍在引用该对象"


def test_kb_delete_reports_unknown_name(rag_home, capsys):
    exit_code = _run(react_agent_cli._cmd_kb_delete, name="没有这个库", yes=True)

    assert exit_code == 2
    assert "未找到知识库" in capsys.readouterr().out
