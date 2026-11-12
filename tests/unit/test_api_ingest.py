from fastapi.testclient import TestClient

from rag_service.api.app import app
from rag_service.api.dependencies import get_ingestion_service
from rag_service.domain.errors import ProviderError
from rag_service.domain.models import FailedDocument, IngestionReport


class StubIngestion:
    def __init__(self, report: IngestionReport | None = None, error: Exception | None = None) -> None:
        self.report = report or IngestionReport()
        self.error = error
        self.forced: list[bool] = []

    def run(self, force: bool = False) -> IngestionReport:
        self.forced.append(force)
        if self.error:
            raise self.error
        return self.report


def client_with(stub: StubIngestion) -> TestClient:
    app.dependency_overrides[get_ingestion_service] = lambda: stub
    return TestClient(app)


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_ingest_returns_the_report() -> None:
    report = IngestionReport(new=13, chunks_written=67, failed=[FailedDocument(path="roto.pdf", error="bad")])
    response = client_with(StubIngestion(report)).post("/ingest")
    assert response.status_code == 200
    body = response.json()
    assert body["new"] == 13
    assert body["chunks_written"] == 67
    assert body["failed"] == [{"path": "roto.pdf", "error": "bad"}]


def test_ingest_passes_force_flag() -> None:
    stub = StubIngestion()
    client_with(stub).post("/ingest", params={"force": "true"})
    assert stub.forced == [True]


def test_unavailable_dependency_returns_503() -> None:
    response = client_with(StubIngestion(error=ProviderError("Database unavailable"))).post("/ingest")
    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}


def test_health_does_not_need_the_database() -> None:
    assert TestClient(app).get("/health").json() == {"status": "ok"}
