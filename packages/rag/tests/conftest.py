import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from evidence_reflective_rag.api import create_router
from evidence_reflective_rag.config import Settings
from evidence_reflective_rag.container import Container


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
