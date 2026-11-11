"""Shared fixtures. Every test starts with no service configuration in the environment."""

import pytest

from rag_service.config.settings import Settings, get_settings


@pytest.fixture(autouse=True)
def clean_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)
    get_settings.cache_clear()
