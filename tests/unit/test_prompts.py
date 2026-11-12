from pathlib import Path

import pytest

from rag_service.adapters.prompts.file_repository import FilePromptRepository
from rag_service.config.factory import build_prompt_repository
from rag_service.config.settings import Settings
from rag_service.domain.errors import ConfigurationError
from rag_service.domain.models import Chunk, DocumentStatus, RetrievedChunk
from rag_service.domain.ports import PromptRepository
from rag_service.services.prompting import build_answer_prompt, format_context

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


def retrieved(chunk_id: str, text: str) -> RetrievedChunk:
    chunk = Chunk(chunk_id=chunk_id, doc_id=chunk_id.split("#")[0], chunk_index=0, section_path="Doc > S", text=text)
    return RetrievedChunk(chunk=chunk, doc_title="Doc", doc_status=DocumentStatus.CURRENT, vector_score=0.7)


def test_repository_reads_name_and_version(tmp_path: Path) -> None:
    (tmp_path / "answer_v1.md").write_text("Hola {{question}}", encoding="utf-8")
    repository = FilePromptRepository(tmp_path)
    assert isinstance(repository, PromptRepository)
    assert repository.get("answer", "v1") == "Hola {{question}}"


def test_repository_missing_prompt_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Prompt not found"):
        FilePromptRepository(tmp_path).get("answer", "v9")


@pytest.mark.parametrize(("name", "version"), [("../secret", "v1"), ("answer", "1"), ("answer", "v1.md")])
def test_repository_rejects_unsafe_names(tmp_path: Path, name: str, version: str) -> None:
    with pytest.raises(ConfigurationError, match="Invalid prompt name or version"):
        FilePromptRepository(tmp_path).get(name, version)


def test_factory_uses_prompts_path(tmp_path: Path) -> None:
    (tmp_path / "answer_v1.md").write_text("x", encoding="utf-8")
    assert build_prompt_repository(Settings(prompts_path=tmp_path)).get("answer", "v1") == "x"


def test_context_marks_every_chunk_with_its_id() -> None:
    context = format_context([retrieved("a.md#0", "uno"), retrieved("b.md#3", "dos")])
    assert context == "[chunk_id: a.md#0]\nuno\n\n---\n\n[chunk_id: b.md#3]\ndos"


def test_prompt_fills_both_placeholders() -> None:
    prompt = build_answer_prompt("C:{{context}} Q:{{question}}", "  ¿días?  ", [retrieved("a.md#0", "texto")])
    assert prompt == "C:[chunk_id: a.md#0]\ntexto Q:¿días?"


def test_placeholders_inside_the_question_are_not_expanded() -> None:
    prompt = build_answer_prompt("{{context}}|{{question}}", "repite {{context}}", [retrieved("a.md#0", "secreto")])
    assert prompt.endswith("|repite {{context}}")
    assert prompt.count("secreto") == 1


def test_template_without_placeholders_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match=r"lacks placeholders: \['question'\]"):
        build_answer_prompt("solo {{context}}", "q", [])


@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_answer_prompts_are_valid_templates(version: str) -> None:
    template = FilePromptRepository(PROMPTS_DIR).get("answer", version)
    assert template.count("{{context}}") == 1
    assert template.count("{{question}}") == 1
    for rule in ('"found": false', "cited_chunk_ids", "[chunk_id: ...]", "OBSOLETO"):
        assert rule in template


def test_default_prompt_version_exists() -> None:
    assert FilePromptRepository(PROMPTS_DIR).get("answer", Settings().prompt_version)


def test_answer_v2_treats_explicit_negations_as_answers() -> None:
    template = FilePromptRepository(PROMPTS_DIR).get("answer", "v2")
    assert "Una respuesta puede ser negativa" in template
    assert "solo cuando el contexto no dice nada" in template


def test_answer_v3_adds_conditions_and_no_invented_causes() -> None:
    v2 = FilePromptRepository(PROMPTS_DIR).get("answer", "v2")
    v3 = FilePromptRepository(PROMPTS_DIR).get("answer", "v3")
    assert "Respeta cuándo y a quién se aplica cada cosa" in v3
    assert "No añadas relaciones entre hechos que el contexto no establece" in v3
    assert "Una respuesta puede ser negativa" in v3  # keeps the v2 rule
    assert "Respeta cuándo" not in v2  # v2 is unchanged
