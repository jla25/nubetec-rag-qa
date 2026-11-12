"""HTTP endpoints. They translate HTTP to service calls and nothing else."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, StringConstraints

from rag_service.api.dependencies import get_ingestion_service, get_query_service
from rag_service.domain.models import Answer, IngestionReport
from rag_service.services.ingestion import IngestionService
from rag_service.services.query import QueryService

MAX_QUESTION_CHARS = 1000

router = APIRouter()


class AskRequest(BaseModel):
    """Body of POST /ask. An empty, blank or too long question is rejected with 422."""

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)]


@router.post("/ingest", response_model=IngestionReport)
def ingest(
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    force: Annotated[bool, Query(description="Re-process every document even if unchanged")] = False,
) -> IngestionReport:
    """Index the corpus folder. Running it again without changes does not duplicate anything."""
    return service.run(force=force)


@router.post("/ask", response_model=Answer)
def ask(request: AskRequest, service: Annotated[QueryService, Depends(get_query_service)]) -> Answer:
    """Answer a question using only the current internal documentation, with its sources."""
    return service.ask(request.question)
