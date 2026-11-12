"""Fitness function: services depend on ports only, never on adapters, config or the API."""

import ast
from pathlib import Path

import rag_service.services

SERVICES_DIR = Path(rag_service.services.__file__).parent
FORBIDDEN = ("rag_service.adapters", "rag_service.config", "rag_service.api")


def test_services_do_not_import_adapters_config_or_api() -> None:
    offenders: list[str] = []
    for path in SERVICES_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [f"{path.name}: {n}" for n in names if n.startswith(FORBIDDEN)]
    assert offenders == []
