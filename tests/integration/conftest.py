"""Fixtures for tests that need a real Postgres with pgvector.

They use a separate database (TEST_DATABASE_URL, "rag_test" in docker-compose) so the data
of the running service is never touched. Tables are dropped before every test.
"""

import os
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import conninfo, sql

from rag_service.adapters.vectorstore.pgvector import PgVectorStore

TEST_DIMENSION = 8


def _test_database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set: integration tests need Postgres")
    return url


def _ensure_database(url: str) -> None:
    params = conninfo.conninfo_to_dict(url)
    name = params["dbname"]
    maintenance = conninfo.make_conninfo(url, dbname="postgres")
    try:
        with psycopg.connect(maintenance, autocommit=True) as conn:
            exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
            if not exists:
                conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres is not reachable: {exc}")


@pytest.fixture
def database_url() -> Iterator[str]:
    url = _test_database_url()
    _ensure_database(url)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents")
    yield url


@pytest.fixture
def dimension() -> int:
    return TEST_DIMENSION


@pytest.fixture
def store(database_url: str, dimension: int) -> PgVectorStore:
    vector_store = PgVectorStore(database_url=database_url, dimension=dimension)
    vector_store.initialize()
    return vector_store
