import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import rag_service.evaluation
from rag_service.adapters.llm.fake import FakeLLM
from rag_service.adapters.privacy.regex_guard import RegexPrivacyGuard
from rag_service.domain.errors import ProviderTimeoutError
from rag_service.domain.models import Answer, Chunk, DocumentStatus, RetrievedChunk, Source
from rag_service.evaluation.dataset import EvalQuestion, load_questions
from rag_service.evaluation.metrics import check_answer, content_matches, doc_matches, first_hit_rank
from rag_service.evaluation.runner import EvaluationRunner, format_summary
from rag_service.services.query import NOT_FOUND_ANSWER, QueryService

QUESTIONS_FILE = Path(__file__).resolve().parents[2] / "eval" / "questions.json"


def test_evaluation_set_matches_the_spec() -> None:
    questions = load_questions(QUESTIONS_FILE)
    assert [q.id for q in questions] == list(range(1, 16))
    assert sorted(q.id for q in questions if q.category == "trampa") == [4, 5, 6, 13, 14]
    assert sorted(q.id for q in questions if not q.expected_found) == [13, 14]
    assert sorted(q.id for q in questions if q.current_version) == [3, 5, 6]
    assert [q.id for q in questions if q.expected_redactions] == [15]
    for q in questions:
        assert bool(q.expected_docs) == q.expected_found
        assert bool(q.expected_content) == q.expected_found
        assert all(group for group in q.expected_content)


def test_lexical_set_is_separate_and_answerable() -> None:
    questions = load_questions(QUESTIONS_FILE.with_name("questions_lexical.json"))
    assert [q.id for q in questions] == list(range(101, 110))
    assert {q.category for q in questions} == {"lexico"}
    assert all(q.expected_found and q.expected_docs and q.expected_content for q in questions)
    main_ids = {q.id for q in load_questions(QUESTIONS_FILE)}
    assert main_ids.isdisjoint(q.id for q in questions)


def test_conditions_set_is_a_separate_held_out_set() -> None:
    questions = load_questions(QUESTIONS_FILE.with_name("questions_conditions.json"))
    assert [q.id for q in questions] == list(range(201, 209))
    assert {q.category for q in questions} == {"condicion"}
    assert all(q.expected_found and q.expected_docs and q.expected_content for q in questions)
    other_ids = {q.id for q in load_questions(QUESTIONS_FILE)}
    other_ids |= {q.id for q in load_questions(QUESTIONS_FILE.with_name("questions_lexical.json"))}
    assert other_ids.isdisjoint(q.id for q in questions)


def test_duplicated_ids_are_rejected(tmp_path: Path) -> None:
    item = {"id": 1, "category": "nominal", "question": "q", "expected_found": False}
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"questions": [item, item]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicated question ids"):
        load_questions(path)


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalQuestion.model_validate({"id": 1, "category": "nominal", "question": "q", "expected_found": True,
                                     "expected_contnet": []})


def test_doc_prefixes_and_ranks() -> None:
    assert doc_matches("02-politica-vacaciones.md", ["02"])
    assert not doc_matches("12-politica-licencias-y-permisos.pdf", ["1", "2"])
    assert first_hit_rank(["07-a.md", "03-b.md", "03-b.md"], ["03", "13"]) == 2
    assert first_hit_rank(["07-a.md"], ["03"]) is None


def test_content_groups_are_plain_case_insensitive_substrings() -> None:
    groups = [["12 días", "12 dias"], ["hasta 5", "5 días"]]
    assert content_matches("Tienes 12 DIAS y puedes adelantar hasta 5.", groups)
    assert not content_matches("Tienes 12 días.", groups)
    assert not content_matches("Tienes 1[2] dias", [["1.2 dias"]])  # no regex semantics


def source(doc_id: str) -> Source:
    return Source(doc_id=doc_id, title="t", section="s", chunk_id=f"{doc_id}#0", snippet="x",
                  status=DocumentStatus.CURRENT)


Q5 = EvalQuestion(id=5, category="trampa", question="¿Extranjero?", expected_docs=["03"], expected_found=True,
                  expected_content=[["30 días", "30 dias"]], forbidden_content=["10 días"], forbidden_docs=["04"],
                  current_version=True)


def answer(found: bool, text: str, docs: list[str], redactions: list[str] | None = None) -> Answer:
    return Answer(request_id="r", found=found, answer=text, sources=[source(d) for d in docs],
                  redactions=redactions or [])


def test_check_answer_all_pass() -> None:
    checks = check_answer(Q5, answer(True, "Máximo 30 días naturales al año.", ["03-remoto.md"]))
    assert all(checks.values())


def test_check_answer_detects_obsolete_figures_and_documents() -> None:
    checks = check_answer(Q5, answer(True, "Antes eran 10 días, ahora 30 días.", ["03-remoto.md", "04-hibrido.md"]))
    assert checks["content"] and checks["sources"]
    assert not checks["forbidden_content"]
    assert not checks["forbidden_docs"]


def test_check_answer_abstention_and_redactions() -> None:
    q13 = EvalQuestion(id=13, category="trampa", question="¿Comedor?", expected_found=False)
    assert all(check_answer(q13, answer(False, NOT_FOUND_ANSWER, [])).values())
    assert not check_answer(q13, answer(True, "De 13 a 15 h", ["03-remoto.md"]))["found"]
    q15 = EvalQuestion(id=15, category="limite", question="RFC", expected_docs=["07"], expected_found=True,
                       expected_content=[["15"]], expected_redactions=["RFC"])
    assert not check_answer(q15, answer(True, "El 15", ["07-faq.md"]))["redactions"]
    assert check_answer(q15, answer(True, "El 15", ["07-faq.md"], ["RFC"]))["redactions"]


class StubRetriever:
    def __init__(self) -> None:
        self.questions: list[str] = []

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        self.questions.append(question)
        chunk = Chunk(chunk_id="03-remoto.md#4", doc_id="03-remoto.md", chunk_index=4, section_path="R > E",
                      text="Documento: R\nSección: R > E\n\nMáximo 30 días naturales.")
        return [RetrievedChunk(chunk=chunk, doc_title="R", doc_status=DocumentStatus.CURRENT, vector_score=0.75,
                               fused_score=0.75)]


class Prompts:
    def get(self, name: str, version: str) -> str:
        return "{{context}} {{question}}"


def runner_with(replies: list, sleeps: list[float] | None = None) -> tuple[EvaluationRunner, StubRetriever]:
    retriever = StubRetriever()
    query = QueryService(RegexPrivacyGuard(), retriever, FakeLLM(replies), Prompts(), "v2", 5, 0.58)
    sleep_log = sleeps if sleeps is not None else []
    return EvaluationRunner(RegexPrivacyGuard(), retriever, query, top_k=5, sleep=sleep_log.append), retriever


GOOD = {"found": True, "answer": "30 días naturales.", "cited_chunk_ids": ["03-remoto.md#4"]}
BAD = {"found": True, "answer": "10 días.", "cited_chunk_ids": ["03-remoto.md#4"]}


def test_runner_repeats_and_detects_unstable_questions() -> None:
    sleeps: list[float] = []
    runner, _ = runner_with([GOOD, BAD, GOOD], sleeps)
    report = runner.run([Q5], repeats=3, delay_s=0.5)
    [result] = report["questions"]
    assert [run["passed"] for run in result["runs"]] == [True, False, True]
    assert result["pass_rate"] == 0.667
    assert result["stable"] is False
    assert result["retrieval"]["retrieved_docs"] == ["03-remoto.md"]
    assert result["retrieval"]["first_hit_rank"] == 1
    assert sleeps == [0.5, 0.5, 0.5]
    summary = report["summary"]
    assert summary["retrieval"]["hit_rate_at_k"] == {"hits": 1, "total": 1, "rate": 1.0}
    assert summary["retrieval"]["mrr"] == 1.0
    assert summary["answers"]["runs_passed"] == {"hits": 2, "total": 3, "rate": 0.667}
    assert summary["answers"]["current_version"] == {"hits": 2, "total": 3, "rate": 0.667}
    assert summary["unstable_questions"] == [5]
    assert summary["errors"] == 0


def test_runner_records_errors_and_goes_on() -> None:
    runner, _ = runner_with([ProviderTimeoutError("lento"), GOOD])
    report = runner.run([Q5], repeats=2)
    first, second = report["questions"][0]["runs"]
    assert first == {"error": "ProviderTimeoutError: lento", "passed": False}
    assert second["passed"] is True
    assert report["summary"]["errors"] == 1


def test_runner_masks_the_question_before_measuring_retrieval() -> None:
    runner, retriever = runner_with([GOOD])
    q = Q5.model_copy(update={"question": "Mi RFC es GODE561231GR8, ¿extranjero?"})
    runner.run([q], repeats=1)
    assert all("GODE561231GR8" not in asked for asked in retriever.questions)


def test_format_summary_lists_every_question() -> None:
    runner, _ = runner_with([GOOD, GOOD])
    text = format_summary(runner.run([Q5, Q5.model_copy(update={"id": 6})], repeats=1))
    assert "hit rate 2/2 (1.00) · MRR 1.0" in text
    assert "correctas 2/2 (1.00)" in text
    assert " 5  trampa     1/1   sí       1" in text
    assert "Inestables: ninguna · Errores: 0" in text


def test_evaluation_depends_only_on_domain_and_services() -> None:
    forbidden = ("rag_service.adapters", "rag_service.config", "rag_service.api")
    offenders = []
    for path in Path(rag_service.evaluation.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(forbidden):
                offenders.append(f"{path.name}: {node.module}")
    assert offenders == []


def test_runner_measures_retrieval_time_and_supports_retrieval_only() -> None:
    ticks = iter([1.0, 1.25, 2.0, 2.5])
    retriever = StubRetriever()
    llm = FakeLLM([])
    query = QueryService(RegexPrivacyGuard(), retriever, llm, Prompts(), "v2", 5, 0.58)
    runner = EvaluationRunner(RegexPrivacyGuard(), retriever, query, top_k=5, clock=lambda: next(ticks))
    report = runner.run([Q5, Q5.model_copy(update={"id": 6})], repeats=0)
    assert [r["retrieval"]["duration_ms"] for r in report["questions"]] == [250.0, 500.0]
    assert report["summary"]["retrieval"]["mean_ms"] == 375.0
    assert report["summary"]["answers"]["runs_passed"] == {"hits": 0, "total": 0, "rate": None}
    assert llm.prompts == []
    assert "media 375.0 ms" in format_summary(report)
