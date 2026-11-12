"""Prompt repository backed by files: <prompts_path>/<name>_<version>.md.

Prompts live outside the code so they can be reviewed, diffed and versioned on their own.
Changing a prompt means adding a new version file (answer_v2.md) and switching
PROMPT_VERSION, so every answer can be traced to the exact prompt that produced it.
"""

import re
from pathlib import Path

from rag_service.domain.errors import ConfigurationError

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_VERSION = re.compile(r"^v\d+$")


class FilePromptRepository:
    """Loads prompt templates from a folder."""

    def __init__(self, base_path: Path) -> None:
        self._base_path = base_path

    def get(self, name: str, version: str) -> str:
        if not _NAME.match(name) or not _VERSION.match(version):
            raise ConfigurationError(f"Invalid prompt name or version: {name!r} {version!r}")
        path = self._base_path / f"{name}_{version}.md"
        if not path.is_file():
            raise ConfigurationError(f"Prompt not found: {path}")
        return path.read_text(encoding="utf-8")
