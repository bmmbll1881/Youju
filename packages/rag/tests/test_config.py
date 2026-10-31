import pytest
from pydantic import ValidationError

from evidence_reflective_rag.config import Settings


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVE_TOP_K", "9")
    monkeypatch.setenv("RAG_ENABLE_RERANK", "false")
    settings = Settings()
    assert settings.retrieve_top_k == 9
    assert settings.enable_rerank is False
    assert settings.rrf_k == 60


def test_ollama_embedding_configuration_is_available():
    settings = Settings(
        embedding_provider="ollama",
        embedding_model="qwen3-embedding:4b",
        embedding_dimensions=2560,
        embedding_base_url="http://127.0.0.1:11434",
    )
    assert settings.embedding_provider == "ollama"
    assert settings.embedding_dimensions == 2560


def test_rrf_k_is_persisted_and_can_be_overridden(monkeypatch):
    monkeypatch.setenv("RAG_RRF_K", "75")
    settings = Settings()
    assert settings.rrf_k == 75
    assert settings.override(rrf_k=90).rrf_k == 90


def test_dotenv_is_read_as_utf8(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("RAG_DATA_DIR=数据目录\n", encoding="utf-8")
    assert Settings().data_dir.name == "数据目录"


def test_single_field_bounds_are_validated():
    with pytest.raises(ValidationError):
        Settings(port=65536)
    with pytest.raises(ValidationError):
        Settings(evidence_min_score=1.01)


def test_to_dict_and_override_return_json_safe_validated_configuration(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    overridden = settings.override(port=9000, max_retrieval_rounds=1, max_reflection_rounds=0)
    assert overridden.port == 9000
    assert overridden.to_dict()["data_dir"] == str(tmp_path / "data")


@pytest.mark.parametrize(
    "settings",
    [
        {"retrieve_top_k": 0},
        {"max_retrieval_rounds": 3},
        {"max_retrieval_rounds": 1, "max_reflection_rounds": 1},
    ],
)
def test_invalid_budget_configuration_fails(settings):
    with pytest.raises(ValidationError):
        Settings(**settings)
