"""Faithfulness judge: how much of an answer is supported by the sources it cites.

An LLM (JUDGE_MODEL, more capable than the answering model) splits the answer into atomic
claims and marks each one as supported or not by the cited chunks. The score is computed here,
not by the model: supported claims / total claims. Asking the model for a list of claims instead
of a number makes the verdict reviewable line by line and the score reproducible from it.
Only used by the evaluation, never by /ask.
"""

from collections.abc import Sequence

from rag_service.domain.models import FaithfulnessVerdict, JudgeOutput, RetrievedChunk
from rag_service.domain.ports import LLM, PromptRepository
from rag_service.services.prompting import build_judge_prompt


class LLMJudge:
    """FaithfulnessJudge backed by an LLM and a versioned prompt (prompts/judge_<version>.md)."""

    def __init__(self, llm: LLM, prompts: PromptRepository, prompt_version: str) -> None:
        self._llm = llm
        self._template = prompts.get("judge", prompt_version)

    def judge(self, answer: str, sources: Sequence[RetrievedChunk]) -> FaithfulnessVerdict:
        output = self._llm.complete_json(build_judge_prompt(self._template, answer, sources), JudgeOutput)
        total = len(output.claims)
        unsupported = [check.claim for check in output.claims if not check.supported]
        score = round((total - len(unsupported)) / total, 3) if total else None
        return FaithfulnessVerdict(score=score, claims_total=total, unsupported_claims=unsupported)
