from pathlib import Path

import pytest

from rag_service.adapters.llm.fake import FakeLLM
from rag_service.adapters.llm.gemini import GeminiLLM
from rag_service.adapters.privacy.regex_guard import RegexPrivacyGuard
from rag_service.adapters.prompts.file_repository import FilePromptRepository
from rag_service.config.factory import build_judge
from rag_service.config.settings import Settings
from rag_service.domain.errors import InvalidLLMOutputError
from rag_service.domain.models import Chunk, DocumentStatus, FaithfulnessVerdict, JudgeOutput, RetrievedChunk
from rag_service.domain.ports import FaithfulnessJudge
from rag_service.evaluation.dataset import EvalQuestion
from rag_service.evaluation.runner import EvaluationRunner, format_summary
from rag_service.services.faithfulness import LLMJudge
from rag_service.services.prompting import build_judge_prompt
from rag_service.services.query import QueryService

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


def retrieved(chunk_id: str, text: str, score: float = 0.8) -> RetrievedChunk:
    chunk = Chunk(chunk_id=chunk_id, doc_id=chunk_id.split("#")[0], chunk_index=0, section_path="D > S", text=text)
    return RetrievedChunk(chunk=chunk, doc_title="D", doc_status=DocumentStatus.CURRENT, vector_score=score,
                          fused_score=score)


class Prompts:
    def __init__(self, judge: str = "F:{{sources}} R:{{answer}}") -> None:
        self.templates = {"judge": judge, "answer": "{{context}} {{question}}"}

    def get(self, name: str, version: str) -> str:
        return self.templates[name]


SOURCE = retrieved("01-bienvenida.md#5", "Nubetec es privada y no cotiza en bolsa. La información financiera es confidencial.")


def test_score_is_supported_claims_over_total() -> None:
    llm = FakeLLM([{"claims": [
        {"claim": "Nubetec es privada", "supported": True},
        {"claim": "No cotiza en bolsa", "supported": True},
        {"claim": "Por no cotizar, su información es confidencial", "supported": False},
    ]}])
    verdict = LLMJudge(llm, Prompts(), "v1").judge("Es privada y no cotiza, por lo que...", [SOURCE])
    assert verdict == FaithfulnessVerdict(
        score=0.667, claims_total=3, unsupported_claims=["Por no cotizar, su información es confidencial"]
    )
    assert llm.prompts == [build_judge_prompt("F:{{sources}} R:{{answer}}", "Es privada y no cotiza, por lo que...", [SOURCE])]


def test_answer_without_claims_has_no_score() -> None:
    verdict = LLMJudge(FakeLLM([{"claims": []}]), Prompts(), "v1").judge("", [SOURCE])
    assert (verdict.score, verdict.claims_total) == (None, 0)


def test_invalid_judge_output_propagates() -> None:
    with pytest.raises(InvalidLLMOutputError):
        LLMJudge(FakeLLM([{"claims": "no es una lista"}]), Prompts(), "v1").judge("x", [SOURCE])


def test_judge_prompt_puts_the_sources_and_the_answer() -> None:
    prompt = build_judge_prompt("F:{{sources}} R:{{answer}}", "  repite {{sources}}  ", [SOURCE])
    assert prompt.startswith("F:[chunk_id: 01-bienvenida.md#5]\nNubetec es privada")
    assert prompt.endswith("R:repite {{sources}}")


def test_judge_v1_is_a_valid_template() -> None:
    template = FilePromptRepository(PROMPTS_DIR).get("judge", "v1")
    assert template.count("{{sources}}") == 1
    assert template.count("{{answer}}") == 1
    for rule in ('"claims"', '"supported"', "por lo que", "atómicas"):
        assert rule in template


def test_fake_llm_default_reply_for_the_judge_is_empty() -> None:
    assert FakeLLM().complete_json("cualquier prompt", JudgeOutput) == JudgeOutput()


def test_factory_builds_the_judge_with_its_own_model(tmp_path: Path) -> None:
    (tmp_path / "judge_v1.md").write_text("{{sources}} {{answer}}", encoding="utf-8")
    settings = Settings(llm_provider="gemini", llm_model="gemini-3.5-flash-lite", judge_model="gemini-3.8-flash",
                        gemini_api_key="k", prompts_path=tmp_path)
    judge = build_judge(settings)
    assert isinstance(judge, LLMJudge) and isinstance(judge, FaithfulnessJudge)
    assert isinstance(judge._llm, GeminiLLM) and judge._llm._model == "gemini-3.8-flash"
    fallback = build_judge(settings.model_copy(update={"judge_model": None}))
    assert fallback._llm._model == "gemini-3.5-flash-lite"


def test_empty_judge_model_means_none() -> None:
    assert Settings(judge_model="  ").judge_model is None


class OneChunkRetriever:
    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        return [SOURCE]


ACCION = EvalQuestion(id=4, category="trampa", question="¿Precio de la acción?", expected_docs=["01"],
                      expected_found=True, expected_content=[["no cotiza"]])
COMEDOR = EvalQuestion(id=13, category="trampa", question="¿Comedor?", expected_found=False)


def runner(answers: list, verdicts: list) -> EvaluationRunner:
    query = QueryService(RegexPrivacyGuard(), OneChunkRetriever(), FakeLLM(answers), Prompts(), "v2", 5, 0.58)
    judge = LLMJudge(FakeLLM(verdicts), Prompts(), "v1")
    return EvaluationRunner(RegexPrivacyGuard(), OneChunkRetriever(), query, top_k=5, judge=judge)


def test_runner_judges_answered_runs_against_their_cited_chunks() -> None:
    answered = {"found": True, "answer": "No cotiza en bolsa, por lo que es confidencial.", "cited_chunk_ids": ["01-bienvenida.md#5"]}
    abstained = {"found": False, "answer": "", "cited_chunk_ids": []}
    verdict = {"claims": [{"claim": "No cotiza", "supported": True}, {"claim": "por lo que", "supported": False}]}
    report = runner([answered, abstained], [verdict]).run([ACCION, COMEDOR], repeats=1)
    accion_run = report["questions"][0]["runs"][0]
    comedor_run = report["questions"][1]["runs"][0]
    assert accion_run["passed"] is True  # faithfulness does not change pass/fail
    assert accion_run["faithfulness"] == {"score": 0.5, "claims_total": 2, "unsupported_claims": ["por lo que"]}
    assert "faithfulness" not in comedor_run
    assert report["summary"]["faithfulness"] == {
        "judged": 1, "mean_score": 0.5, "with_unsupported_claims": [4], "judge_errors": 0,
    }
    assert "Fidelidad: media 0.5 en 1 respuestas · con afirmaciones no apoyadas: [4] · errores del juez: 0" in (
        format_summary(report)
    )


def test_judge_errors_are_recorded_apart() -> None:
    answered = {"found": True, "answer": "No cotiza.", "cited_chunk_ids": ["01-bienvenida.md#5"]}
    report = runner([answered], [InvalidLLMOutputError("roto")]).run([ACCION], repeats=1)
    run = report["questions"][0]["runs"][0]
    assert run["passed"] is True
    assert run["faithfulness"] == {"error": "InvalidLLMOutputError: roto"}
    assert report["summary"]["faithfulness"]["judge_errors"] == 1
    assert report["summary"]["errors"] == 0


def test_without_judge_nothing_is_judged() -> None:
    query = QueryService(RegexPrivacyGuard(), OneChunkRetriever(),
                         FakeLLM([{"found": True, "answer": "No cotiza.", "cited_chunk_ids": ["01-bienvenida.md#5"]}]),
                         Prompts(), "v2", 5, 0.58)
    report = EvaluationRunner(RegexPrivacyGuard(), OneChunkRetriever(), query, top_k=5).run([ACCION], repeats=1)
    assert report["summary"]["faithfulness"]["judged"] == 0
    assert "Fidelidad" not in format_summary(report)


def test_trace_returns_the_cited_chunks() -> None:
    other = retrieved("02.md#1", "otro")

    class TwoChunks:
        def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
            return [other, SOURCE]

    query = QueryService(RegexPrivacyGuard(), TwoChunks(),
                         FakeLLM([{"found": True, "answer": "x", "cited_chunk_ids": ["01-bienvenida.md#5"]}]), Prompts(), "v2", 5, 0.58)
    trace = query.ask_traced("q")
    assert [c.chunk.chunk_id for c in trace.retrieved] == ["02.md#1", "01-bienvenida.md#5"]
    assert [c.chunk.chunk_id for c in trace.cited_chunks()] == ["01-bienvenida.md#5"]
