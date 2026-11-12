import io
import json
import logging
from collections.abc import Iterator

import pytest

from rag_service.observability import JsonFormatter, configure_logging


@pytest.fixture(autouse=True)
def restore_logger() -> Iterator[None]:
    """configure_logging changes the "rag_service" logger: leave it as other tests expect."""
    logger = logging.getLogger("rag_service")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def test_json_formatter_merges_structured_fields() -> None:
    record = logging.LogRecord("rag_service.query", logging.INFO, __file__, 1, "gate", None, None)
    record.fields = {"request_id": "r1", "step": "gate", "passed": False, "texto": "días"}
    line = JsonFormatter().format(record)
    payload = json.loads(line)
    assert payload["level"] == "INFO"
    assert payload["logger"] == "rag_service.query"
    assert payload["message"] == "gate"
    assert payload["request_id"] == "r1" and payload["passed"] is False
    assert "días" in line  # accents are kept readable
    assert payload["ts"].endswith("+00:00")


def test_configure_logging_is_idempotent_and_does_not_propagate() -> None:
    configure_logging("DEBUG")
    configure_logging("INFO")
    logger = logging.getLogger("rag_service")
    json_handlers = [h for h in logger.handlers if getattr(h, "_rag_json", False)]
    assert len(json_handlers) == 1
    assert logger.level == logging.INFO
    assert logger.propagate is False


def test_configured_logger_writes_json_lines() -> None:
    configure_logging("INFO")
    handler = next(h for h in logging.getLogger("rag_service").handlers if getattr(h, "_rag_json", False))
    stream = io.StringIO()
    previous = handler.setStream(stream)
    try:
        logging.getLogger("rag_service.query").info("llm", extra={"fields": {"step": "llm"}})
    finally:
        handler.setStream(previous)
    assert json.loads(stream.getvalue())["step"] == "llm"
