import pytest

from app.integrations import model


@pytest.fixture(scope="module")
def cached_model_settings(tmp_path_factory):
    config_dir = tmp_path_factory.mktemp("model-settings")
    (config_dir / ".env").write_text("RENT_AGENT_MODE=model\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(config_dir)
        patch.delenv("RENT_AGENT_MODE", raising=False)
        assert model.settings().mode == "model"

    yield

    cached_entries = model.settings.cache_info().currsize
    model.settings.cache_clear()
    assert cached_entries == 0


@pytest.mark.usefixtures("cached_model_settings")
def test_demo_mode_overrides_settings_cached_before_test(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RENT_AGENT_MODE", "demo")

    assert model.settings().mode == "demo"
