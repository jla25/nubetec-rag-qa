"""Builds the services used by the API, once per process.

Services are created on first use, not at import time, so GET /health works even when the
database is down. Tests replace these functions with `app.dependency_overrides`.
"""

from functools import lru_cache

from rag_service.config.factory import build_ingestion_service, build_query_service, build_vector_store
from rag_service.config.settings import get_settings
from rag_service.domain.ports import VectorStore
from rag_service.services.ingestion import IngestionService
from rag_service.services.query import QueryService


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    return build_vector_store(get_settings())


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    return build_ingestion_service(get_settings(), get_vector_store())


@lru_cache(maxsize=1)
def get_query_service() -> QueryService:
    return build_query_service(get_settings(), get_vector_store())
