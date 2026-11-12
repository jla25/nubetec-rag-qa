"""HTTP endpoints. They translate HTTP to service calls and nothing else."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from rag_service.api.dependencies import get_ingestion_service
from rag_service.domain.models import IngestionReport
from rag_service.services.ingestion import IngestionService

router = APIRouter()


@router.post("/ingest", response_model=IngestionReport)
def ingest(
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    force: Annotated[bool, Query(description="Re-process every document even if unchanged")] = False,
) -> IngestionReport:
    """Index the corpus folder. Running it again without changes does not duplicate anything."""
    return service.run(force=force)
