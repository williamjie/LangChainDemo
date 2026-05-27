import os

from examples.real_model_agent.agent import build_model, load_chat_env


def test_load_chat_env_supports_openai_provider(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")

    config = load_chat_env()

    assert config.provider == "openai"
    assert config.api_key == "test-key"
    assert config.model == "gpt-4o-mini"
    assert config.base_url is None


def test_load_chat_env_supports_deepseek_provider(monkeypatch):
    monkeypatch.setenv("CHAT_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")

    config = load_chat_env()

    assert config.provider == "deepseek"
    assert config.api_key == "deepseek-key"
    assert config.model == "deepseek-chat"
    assert config.base_url == "https://api.deepseek.com"


def test_build_model_rejects_unknown_provider():
    try:
        build_model("unknown", "key", "model-name", None)
    except ValueError as exc:
        assert "Unsupported provider" in str(exc)
    else:
        raise AssertionError("expected ValueError for unknown provider")
