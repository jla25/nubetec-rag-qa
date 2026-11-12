"""Evaluation sets: questions with verifiable expectations.

eval/questions.json is the main set (SPEC section 11). eval/questions_lexical.json (phase 3.2.1)
probes exact tokens (codes, acronyms) to compare vector and hybrid retrieval.
eval/questions_conditions.json (phase 3.6) is a held-out set of answers that depend on a
condition (deadline, seniority, amount, who it applies to), used to check prompt answer_v3.

Expectations are deliberately simple so anyone can check them by eye:
- expected_docs: document number prefixes ("02" matches "02-politica-vacaciones.md"). Retrieval
  hits when any of them is in the top k; the answer must cite at least one of them.
- expected_content: groups of plain substrings, compared in lower case. Every group must match
  at least one alternative ("30 días" or "30 dias"). Never regular expressions.
- forbidden_content / forbidden_docs: what must NOT appear (the obsolete policy and its figures).
- current_version: the question checks that only the current version of a policy is used.
- expected_redactions: personal data types the privacy guard must report.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvalQuestion(BaseModel):
    """One question of the evaluation set and what a correct answer looks like."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: int
    category: Literal["nominal", "limite", "trampa", "lexico", "condicion"]
    question: str = Field(min_length=1)
    expected_docs: list[str] = Field(default_factory=list)
    expected_found: bool
    expected_content: list[list[str]] = Field(default_factory=list)
    forbidden_content: list[str] = Field(default_factory=list)
    forbidden_docs: list[str] = Field(default_factory=list)
    current_version: bool = False
    expected_redactions: list[str] = Field(default_factory=list)


def load_questions(path: Path) -> list[EvalQuestion]:
    """Read and validate the evaluation set. Ids must be unique."""
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = [EvalQuestion.model_validate(item) for item in data["questions"]]
    ids = [question.id for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicated question ids in {path}")
    return questions
