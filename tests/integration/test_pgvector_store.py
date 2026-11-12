from datetime import date

import psycopg
import pytest

from rag_service.adapters.vectorstore.pgvector import PgVectorStore
from rag_service.domain.errors import ConfigurationError, ProviderError
from rag_service.domain.models import Chunk, Document, DocumentMetadata, DocumentStatus
from rag_service.domain.ports import VectorStore

pytestmark = pytest.mark.integration


def make_document(
    doc_id: str, sha256: str = "h1", status: DocumentStatus = DocumentStatus.CURRENT
) -> Document:
    return Document(
        doc_id=doc_id,
        path=f"/app/docs/{doc_id}",
        title=f"Título {doc_id}",
        content="",
        sha256=sha256,
        metadata=DocumentMetadata(code="RH-POL-001", version="1.0", owner="Recursos Humanos",
                                  valid_from=date(2025, 1, 1)),
        status=status,
    )


def make_chunk(doc_id: str, index: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{index}",
        doc_id=doc_id,
        chunk_index=index,
        section_path=f"Título {doc_id} > Sección {index}",
        page=None,
        text=text,
    )


def axis(dimension: int, position: int) -> list[float]:
    vector = [0.0] * dimension
    vector[position] = 1.0
    return vector


def test_store_satisfies_the_port(store: PgVectorStore) -> None:
    assert isinstance(store, VectorStore)


def test_initialize_is_idempotent(store: PgVectorStore) -> None:
    store.initialize()
    assert store.get_document_hashes() == {}


def test_dimension_change_requires_reindex(database_url: str, store: PgVectorStore) -> None:
    with pytest.raises(ConfigurationError, match="Re-index"):
        PgVectorStore(database_url=database_url, dimension=16).initialize()


def test_upsert_registers_hash_and_chunks(store: PgVectorStore, dimension: int) -> None:
    chunks = [make_chunk("a.md", 0, "uno"), make_chunk("a.md", 1, "dos")]
    written = store.upsert_document(make_document("a.md"), chunks, [axis(dimension, 0), axis(dimension, 1)])
    assert written == 2
    assert store.get_document_hashes() == {"a.md": "h1"}


def test_upsert_replaces_previous_chunks(store: PgVectorStore, dimension: int) -> None:
    old = [make_chunk("a.md", i, f"texto antiguo hospedaje {i}") for i in range(3)]
    store.upsert_document(make_document("a.md"), old, [axis(dimension, i) for i in range(3)])
    store.upsert_document(
        make_document("a.md", sha256="h2"), [make_chunk("a.md", 0, "texto nuevo")], [axis(dimension, 0)]
    )
    assert store.get_document_hashes() == {"a.md": "h2"}
    assert store.search_text("hospedaje", top_k=5, include_obsolete=True) == []
    assert len(store.search_vector(axis(dimension, 0), top_k=10, include_obsolete=True)) == 1


def test_delete_document_removes_its_chunks(store: PgVectorStore, dimension: int) -> None:
    store.upsert_document(make_document("a.md"), [make_chunk("a.md", 0, "uno")], [axis(dimension, 0)])
    store.delete_document("a.md")
    assert store.get_document_hashes() == {}
    assert store.search_vector(axis(dimension, 0), top_k=5, include_obsolete=True) == []


def test_metadata_is_stored(store: PgVectorStore, database_url: str, dimension: int) -> None:
    store.upsert_document(make_document("a.md"), [make_chunk("a.md", 0, "uno")], [axis(dimension, 0)])
    with psycopg.connect(database_url) as conn:
        row = conn.execute("SELECT code, version, owner, valid_from, status FROM documents").fetchone()
    assert row == ("RH-POL-001", "1.0", "Recursos Humanos", date(2025, 1, 1), "current")


def test_search_vector_orders_by_cosine_similarity(store: PgVectorStore, dimension: int) -> None:
    chunks = [make_chunk("a.md", 0, "uno"), make_chunk("a.md", 1, "dos")]
    store.upsert_document(make_document("a.md"), chunks, [axis(dimension, 0), axis(dimension, 1)])
    results = store.search_vector(axis(dimension, 1), top_k=2, include_obsolete=False)
    assert [r.chunk.chunk_id for r in results] == ["a.md#1", "a.md#0"]
    assert results[0].vector_score == pytest.approx(1.0)
    assert results[0].doc_title == "Título a.md"


def test_search_text_matches_spanish_word_forms(store: PgVectorStore, dimension: int) -> None:
    text = "Las vacaciones se solicitan en el portal Gente con 15 días de anticipación."
    store.upsert_document(make_document("a.md"), [make_chunk("a.md", 0, text)], [axis(dimension, 0)])
    results = store.search_text("¿Cómo solicito mis vacaciones?", top_k=5, include_obsolete=False)
    assert [r.chunk.chunk_id for r in results] == ["a.md#0"]
    assert results[0].text_rank == 1


def test_search_text_does_not_stem_twice(store: PgVectorStore, dimension: int) -> None:
    # 'semanas' is stored as 'seman'; stemming the query lexeme again would give 'sem' and miss.
    chunks = [make_chunk("a.md", 0, "Paternidad: 4 semanas"), make_chunk("a.md", 1, "¿Cuánto es el aguinaldo?")]
    store.upsert_document(make_document("a.md"), chunks, [axis(dimension, 0), axis(dimension, 1)])
    results = store.search_text("¿Cuántas semanas de paternidad me dan?", top_k=5, include_obsolete=False)
    assert results[0].chunk.chunk_id == "a.md#0"


def test_question_with_only_stop_words_matches_nothing(store: PgVectorStore, dimension: int) -> None:
    store.upsert_document(make_document("a.md"), [make_chunk("a.md", 0, "de la que el")], [axis(dimension, 0)])
    assert store.search_text("¿de la que?", top_k=5, include_obsolete=False) == []


def test_search_text_returns_nothing_for_unrelated_words(store: PgVectorStore, dimension: int) -> None:
    store.upsert_document(make_document("a.md"), [make_chunk("a.md", 0, "vacaciones")], [axis(dimension, 0)])
    assert store.search_text("hospedaje internacional", top_k=5, include_obsolete=False) == []


def test_obsolete_documents_are_excluded_unless_requested(store: PgVectorStore, dimension: int) -> None:
    store.upsert_document(make_document("new.md"), [make_chunk("new.md", 0, "remoto")], [axis(dimension, 0)])
    store.upsert_document(
        make_document("old.md", status=DocumentStatus.OBSOLETE),
        [make_chunk("old.md", 0, "remoto")],
        [axis(dimension, 0)],
    )
    current_only = store.search_vector(axis(dimension, 0), top_k=5, include_obsolete=False)
    everything = store.search_text("remoto", top_k=5, include_obsolete=True)
    assert [r.chunk.doc_id for r in current_only] == ["new.md"]
    assert {r.chunk.doc_id for r in everything} == {"new.md", "old.md"}
    assert {r.doc_status for r in everything} == {DocumentStatus.CURRENT, DocumentStatus.OBSOLETE}


def test_set_status_marks_a_document_obsolete(store: PgVectorStore, dimension: int) -> None:
    store.upsert_document(make_document("a.md"), [make_chunk("a.md", 0, "uno")], [axis(dimension, 0)])
    store.set_status("a.md", DocumentStatus.OBSOLETE)
    assert store.search_vector(axis(dimension, 0), top_k=5, include_obsolete=False) == []


def test_mismatched_embeddings_are_rejected(store: PgVectorStore, dimension: int) -> None:
    with pytest.raises(ValueError):
        store.upsert_document(make_document("a.md"), [make_chunk("a.md", 0, "uno")], [])
    with pytest.raises(ValueError):
        store.upsert_document(make_document("a.md"), [make_chunk("a.md", 0, "uno")], [[1.0, 0.0]])


def test_unreachable_database_raises_provider_error() -> None:
    unreachable = PgVectorStore(database_url="postgresql://rag:rag@127.0.0.1:1/rag?connect_timeout=2", dimension=8)
    with pytest.raises(ProviderError, match="Database unavailable"):
        unreachable.get_document_hashes()
