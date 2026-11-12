"""FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from rag_service.api.routes import router
from rag_service.config.settings import get_settings
from rag_service.domain.errors import ConfigurationError, DocumentLoadError, InvalidLLMOutputError, ProviderError
from rag_service.observability import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """JSON logs from the start. A bad configuration must not stop /health from answering:
    it is reported when a service is first built."""
    try:
        level = get_settings().log_level
    except ConfigurationError:
        level = "INFO"
    configure_logging(level)
    yield


app = FastAPI(title="nubetec-rag-qa", version="0.1.0", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(InvalidLLMOutputError)
def invalid_llm_output(request: Request, exc: InvalidLLMOutputError) -> JSONResponse:
    """The LLM answered, but twice with output that does not match the expected schema."""
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(ProviderError)
def provider_error(request: Request, exc: ProviderError) -> JSONResponse:
    """An external dependency (database, Gemini) is unavailable: retrying later may work."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(ConfigurationError)
def configuration_error(request: Request, exc: ConfigurationError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.exception_handler(DocumentLoadError)
def document_load_error(request: Request, exc: DocumentLoadError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}
