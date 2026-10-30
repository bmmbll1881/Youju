"""doctor 的嵌入自检：能看出"配置与现有索引是否一致"。

不访问网络：确定性嵌入分支不需要任何服务，Ollama 分支只在真机自检时才会走。
"""

import json
import sqlite3

import react_agent_cli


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
