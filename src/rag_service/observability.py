"""JSON logs for the service.

Every log line is one JSON object: timestamp, level, logger, message and the structured
fields the code attached with `extra={"fields": {...}}`. Only the "rag_service" logger is
configured, so uvicorn keeps its own format. Questions are only logged after the privacy
guard has masked them; with the guard disabled, only their length is recorded.
"""

import json
import logging
import sys
from datetime import UTC, datetime

_ROOT_LOGGER = "rag_service"


class JsonFormatter(logging.Formatter):
    """Formats a log record as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Send "rag_service" logs to stdout as JSON. Safe to call more than once."""
    logger = logging.getLogger(_ROOT_LOGGER)
    logger.setLevel(level)
    logger.propagate = False
    if not any(getattr(handler, "_rag_json", False) for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        handler._rag_json = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
