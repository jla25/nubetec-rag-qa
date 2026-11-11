"""Fitness functions: the domain layer must not depend on outer layers or external libraries."""

import ast
from pathlib import Path

import rag_service.domain

DOMAIN_DIR = Path(rag_service.domain.__file__).parent
ALLOWED_ROOTS = {
    "__future__",
    "collections",
    "datetime",
    "enum",
    "pathlib",
    "typing",
    "pydantic",
    "rag_service",
}


def _imported_modules(source: str) -> list[str]:
    tree = ast.parse(source)
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


def test_domain_imports_only_stdlib_and_pydantic() -> None:
    offenders: list[str] = []
    for path in DOMAIN_DIR.glob("*.py"):
        for module in _imported_modules(path.read_text(encoding="utf-8")):
            root = module.split(".")[0]
            if root not in ALLOWED_ROOTS:
                offenders.append(f"{path.name}: {module}")
            if root == "rag_service" and not module.startswith("rag_service.domain"):
                offenders.append(f"{path.name}: {module}")
    assert offenders == []
