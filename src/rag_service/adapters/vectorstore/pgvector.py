"""PostgreSQL + pgvector store.

One Postgres holds the vectors, the Spanish full-text index and the document registry, so
hybrid search and idempotent ingestion need no extra service.

Decisions:
- The schema (schema.sql) is idempotent and is applied by `initialize()` on start.
- The vector column has a fixed size (EMBEDDINGS_DIM). If the existing table was created with
  another size, `initialize()` fails with a clear message: changing the embeddings model or
  dimension requires re-indexing.
- Vector search is exact (no ANN index): with dozens of chunks it is fast and never misses a
  result. An HNSW index is the step to take when the corpus grows.
- Text search turns the question into an OR of its Spanish lexemes, so a natural-language
  question matches chunks that share some of its important words (stop words are dropped).
  A question made only of stop words matches nothing.
- Replacing a document's chunks happens in one transaction: a reader never sees it half-updated.
- One short-lived connection per operation. A connection pool is the step to take under load.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib import resources

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from rag_service.domain.errors import ConfigurationError, ProviderError
from rag_service.domain.models import Chunk, Document, DocumentStatus, RetrievedChunk

_SELECT_CHUNK = """
    SELECT c.chunk_id, c.doc_id, c.chunk_index, c.section_path, c.page, c.text,
           d.title AS doc_title, d.status AS doc_status
"""

# The question is reduced to its Spanish lexemes (stemmed, without stop words) and they are
# joined with OR. The lexemes are already stemmed, so they go through the 'simple' configuration:
# stemming them a second time with 'spanish' would turn 'seman' (semanas) into 'sem' and miss.
_TEXT_QUERY = """
    to_tsquery('simple', (
        SELECT string_agg(quote_literal(lexeme), ' | ')
        FROM unnest(tsvector_to_array(to_tsvector('spanish', %(query)s))) AS lexeme
    ))
"""


class PgVectorStore:
    """VectorStore backed by PostgreSQL with the pgvector extension."""

    def __init__(self, database_url: str, dimension: int) -> None:
        self._database_url = database_url
        self._dimension = dimension

    def initialize(self) -> None:
        """Create the extension, tables and indexes if missing, and check the vector size."""
        schema = resources.files(__package__).joinpath("schema.sql").read_text(encoding="utf-8")
        with self._connect(register=False) as conn:
            conn.execute(schema.replace("{dimension}", str(self._dimension)))
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
            ).fetchone()
        stored = row[0] if row else None
        if stored != self._dimension:
            raise ConfigurationError(
                f"The chunks table stores vectors of size {stored}, but EMBEDDINGS_DIM is "
                f"{self._dimension}. Re-index: drop the tables (or the volume) and ingest again."
            )

    def get_document_hashes(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT doc_id, sha256 FROM documents").fetchall()
        return {row[0]: row[1] for row in rows}

    def upsert_document(
        self, document: Document, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        if any(len(vector) != self._dimension for vector in embeddings):
            raise ValueError(f"every embedding must have {self._dimension} values")
        meta = document.metadata
        with self._connect() as conn, conn.transaction():
            conn.execute(
                """
                INSERT INTO documents (doc_id, path, title, sha256, code, version, valid_from,
                    valid_to, replaces, owner, updated_on, superseded, status, ingested_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                ON CONFLICT (doc_id) DO UPDATE SET
                    path = EXCLUDED.path, title = EXCLUDED.title, sha256 = EXCLUDED.sha256,
                    code = EXCLUDED.code, version = EXCLUDED.version,
                    valid_from = EXCLUDED.valid_from, valid_to = EXCLUDED.valid_to,
                    replaces = EXCLUDED.replaces, owner = EXCLUDED.owner,
                    updated_on = EXCLUDED.updated_on, superseded = EXCLUDED.superseded,
                    status = EXCLUDED.status, ingested_at = now()
                """,
                (
                    document.doc_id, document.path, document.title, document.sha256,
                    meta.code, meta.version, meta.valid_from, meta.valid_to, meta.replaces,
                    meta.owner, meta.updated_on, meta.superseded, document.status.value,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = %s", (document.doc_id,))
            with conn.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, chunk_index, section_path, page, text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (c.chunk_id, c.doc_id, c.chunk_index, c.section_path, c.page, c.text, list(e))
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )
        return len(chunks)

    def set_status(self, doc_id: str, status: DocumentStatus) -> None:
        """Change the status of a stored document (used when a newer version is found)."""
        with self._connect() as conn:
            conn.execute("UPDATE documents SET status = %s WHERE doc_id = %s", (status.value, doc_id))

    def delete_document(self, doc_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))

    def search_vector(
        self, embedding: Sequence[float], top_k: int, include_obsolete: bool
    ) -> list[RetrievedChunk]:
        sql = f"""
            {_SELECT_CHUNK}, 1 - (c.embedding <=> %(embedding)s::vector) AS score
            FROM chunks c JOIN documents d USING (doc_id)
            WHERE %(include_obsolete)s OR d.status = 'current'
            ORDER BY c.embedding <=> %(embedding)s::vector, c.chunk_id
            LIMIT %(top_k)s
        """
        params = {"embedding": list(embedding), "include_obsolete": include_obsolete, "top_k": top_k}
        with self._connect() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(sql, params).fetchall()
        return [self._to_retrieved(row, vector_score=float(row["score"])) for row in rows]

    def search_text(self, query: str, top_k: int, include_obsolete: bool) -> list[RetrievedChunk]:
        sql = f"""
            WITH q AS (SELECT {_TEXT_QUERY} AS tsq)
            {_SELECT_CHUNK}, ts_rank_cd(c.tsv, q.tsq) AS score
            FROM chunks c JOIN documents d USING (doc_id), q
            WHERE c.tsv @@ q.tsq AND (%(include_obsolete)s OR d.status = 'current')
            ORDER BY score DESC, c.chunk_id
            LIMIT %(top_k)s
        """
        params = {"query": query, "include_obsolete": include_obsolete, "top_k": top_k}
        with self._connect() as conn, conn.cursor(row_factory=dict_row) as cursor:
            rows = cursor.execute(sql, params).fetchall()
        return [self._to_retrieved(row, text_rank=rank) for rank, row in enumerate(rows, 1)]

    @staticmethod
    def _to_retrieved(
        row: dict, vector_score: float | None = None, text_rank: int | None = None
    ) -> RetrievedChunk:
        chunk = Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            chunk_index=row["chunk_index"],
            section_path=row["section_path"],
            page=row["page"],
            text=row["text"],
        )
        return RetrievedChunk(
            chunk=chunk,
            doc_title=row["doc_title"],
            doc_status=DocumentStatus(row["doc_status"]),
            vector_score=vector_score,
            text_rank=text_rank,
        )

    @contextmanager
    def _connect(self, register: bool = True) -> Iterator[psycopg.Connection]:
        try:
            with psycopg.connect(self._database_url) as conn:
                if register:
                    register_vector(conn)
                yield conn
        except psycopg.OperationalError as exc:
            raise ProviderError(f"Database unavailable: {exc}") from exc
