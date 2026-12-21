"""File and environment isolation for V2 dialogue model tests."""

import os

import pytest
from pydantic_settings import DotEnvSettingsSource

from app.rental_agent import model_config


@pytest.fixture(autouse=True)
def isolate_v2_dialogue_model_test_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep dialogue model tests independent of machine-level model config."""
    for key in tuple(os.environ):
        if key.upper().startswith("RENT_AGENT_"):
            monkeypatch.delenv(key)

    def ignore_dotenv_source(*_args: object, **_kwargs: object) -> dict[str, str]:
        return {}

    def reject_model_env_file(*_args: object, **_kwargs: object) -> dict[str, str]:
        raise AssertionError("V2 dialogue tests must not read model_env_file")

    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_file", ignore_dotenv_source)
    monkeypatch.setattr(model_config, "dotenv_values", reject_model_env_file)
