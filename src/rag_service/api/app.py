"""FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(title="nubetec-rag-qa", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}
