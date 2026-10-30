import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evidence_reflective_rag.api import create_router
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container


@pytest.fixture(autouse=True)
def _isolate_embedding_env(monkeypatch):
    """测试一律使用确定性嵌入，不受仓库根 .env 里的 Ollama 配置影响。

    工程默认（.env）指向本机 Ollama，但单测必须零外部依赖、毫秒级；
    环境变量优先级高于 .env，所以这里钉住 provider/维度就能隔离。
    需要验证其它后端的用例会显式传参，不会被它影响。
    """
    for key in list(os.environ):
        if key.startswith("RAG_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RAG_EMBEDDING_PROVIDER", "deterministic")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSIONS", "384")


@pytest.fixture
def container(tmp_path):
    instance = Container(Settings(data_dir=tmp_path / "data"))
    instance.initialize()
    return instance


@pytest.fixture
def client(container):
    app = FastAPI()
    app.include_router(create_router(container))
    return TestClient(app)
