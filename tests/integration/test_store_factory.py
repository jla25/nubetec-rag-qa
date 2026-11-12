import pytest

from rag_service.config.factory import build_vector_store
from rag_service.config.settings import Settings
from rag_service.domain.ports import VectorStore

pytestmark = pytest.mark.integration


def test_factory_builds_an_initialized_store(database_url: str) -> None:
    store = build_vector_store(Settings(database_url=database_url, embeddings_dim=8))
    assert isinstance(store, VectorStore)
    assert store.get_document_hashes() == {}
