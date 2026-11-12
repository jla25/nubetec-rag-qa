"""FastAPI application entry point."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from rag_service.api.routes import router
from rag_service.domain.errors import ConfigurationError, DocumentLoadError, ProviderError

app = FastAPI(title="nubetec-rag-qa", version="0.1.0")
app.include_router(router)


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
